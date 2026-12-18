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
"""Model-agnostic driver for sequential (eagle / MTP) speculative decoding.

Every sequential unified spec-decode module in the tree runs the same seven
phases -- merge, verify, mask, accept, shift, propose, pack -- and differs only
in how it calls its target, how it calls its draft, and what per-step cache
bookkeeping the draft needs. :class:`SequentialDriver` owns the phases; a model
contributes a verify callable and a :class:`SequentialProposer`.

The two adapters are deliberately not ``Module`` subclasses. The driver
registers the target and draft modules under the same attribute names the
hand-written modules used, so weight loading, ``state_dict`` keys and the
weights registry are unchanged.

The driver runs on graph values, but nothing outside it has to. A caller may
pass experimental :class:`~max.tensor.Tensor` inputs, one per
device, and gets ``Tensor`` outputs back; a proposer that subclasses
:class:`TensorAdapter`, and a verify wrapped in :func:`tensor_compat_verify`, read and
return ``Tensor`` values too. Both convert at the boundary, so a ModuleV3
model never reaches for the graph API.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Generic, Literal, NamedTuple, Protocol

from max import functional as F
from max import tree
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    DimLike,
    Graph,
    ProfileScopeColor,
    TensorType,
    TensorValue,
    TensorValueLike,
    Value,
    ops,
)
from max.nn import Module as ModuleV3
from max.nn._graph_ops import topk_fused_sampling_with_dist
from max.nn._graph_ops.sampling import (
    AcceptanceSampler,
    LogitPenalties,
    _draft_step_seed,
    _reshape_target_logits,
)
from max.nn.common_layers.mesh_axis import DP, replica_size
from max.nn.kv_cache import KVCacheInputsPerDevice, PagedCacheValues
from max.nn.legacy.layer import Module
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.kv_cache.paged_kv_cache.increment_cache_lengths import (
    increment_cache_lengths_from_counts,
)
from max.tensor import Tensor
from max.tensor.realization_context import current_realization_context
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)
from typing_extensions import TypeVar, override

from ._tensor_compat import as_graph_values, as_tensors
from .config import (
    MAGIC_DRAFT_TOKEN_ID,
    SpeculativeConfig,
)
from .draft_prefix import merge_draft_prefixes, prefix_row_indices
from .draft_scores import top_token_logit
from .ragged_token_merger import (
    RaggedTokenMerger,
    _shape_to_scalar,
    compute_host_merged_offsets,
)
from .spec_input_types import (
    SpecDecodeGraphSignature,
    SpecDecodeInputTypeSpec,
    draft_probs_rows_name,
    replica_leader_devices,
    without_mixed_step_split,
)
from .spec_target import Verified
from .spec_width_policy import declares_skippable_draft
from .unified_graph_ops import (
    DraftRowParameters,
    acceptance_verdict,
    accepted_index_per_device,
    apply_overlap_bitmask,
    broadcast_per_device,
    gather_accepted_hidden_states,
    gather_rows_per_device,
    join_replica_rows,
    merge_tokens_and_host_offsets,
    pick_next_tokens,
    replica_rows,
    replica_verdict,
    shift_corrected_tokens,
)
from .verify_budget import (
    floored_survival,
    merged_draft_counts,
    rows_without_proposals,
    select_replica_verify_lengths,
)

__all__ = [
    "CarryDimNames",
    "DecodeKVSwap",
    "DistributedInputs",
    "DraftCache",
    "DraftStepInput",
    "Proposed",
    "ReuseSpec",
    "SequentialBatch",
    "SequentialDriver",
    "SequentialProposer",
    "TensorAdapter",
    "gather_prefix_rows",
    "gather_variable_rows",
    "gather_verify_or_tail",
    "gather_verify_prefix",
    "mesh_verify_lengths",
    "replica_size",
    "replica_variable_rows",
    "replica_verify_prefix",
    "slice_requests",
    "tensor_compat_verify",
    "variable_row_offsets",
]

_T = TypeVar("_T", TensorValue, Tensor, default=TensorValue)
"""The value type adapters see: a graph value, or an experimental ``Tensor``."""

_B = TypeVar("_B", BufferValue, Tensor, default=BufferValue)
"""The buffer type adapters see, ``Tensor`` alongside a ``Tensor`` :obj:`_T`."""

_V = TypeVar("_V", Value[Any], Tensor, default=Value[Any])
"""The type of an input the driver passes through without reading."""


TensorLike = TypeVar("TensorLike", TensorValue, Tensor)
"""Constrains a call's inputs to all graph values or all ``Tensor`` values,
and returns its outputs as the same type."""

BufferLike = TypeVar("BufferLike", BufferValue, Tensor)
"""The buffer counterpart of :obj:`TensorLike`."""


class _DraftPass(NamedTuple):
    """One draft pass's loop-carried values."""

    padded_tokens: TensorValue
    """The step's ``[batch_size]`` token, padded for the fixed output."""
    next_draft_tokens: TensorValue
    """The step's unpadded ``[rows]`` token, the next pass's input."""
    step_dists: list[TensorValue] | None
    """The sampled proposal's distribution, one per device that keeps it,
    as :meth:`SequentialDriver._propose` returns them; argmax proposals
    carry none."""
    step_score: TensorValue | None
    """The pass's head-free score, set only under a per-row verify."""
    carry_hidden: list[TensorValue]
    """The hidden carry, one entry per device."""
    cache_lengths: list[TensorValue]
    """The draft cache lengths, one entry per device."""
    context_lengths: list[TensorValue]
    """The batch context lengths, one entry per device."""


class TensorAdapter:
    """Marks a proposer that runs on experimental ``Tensor`` values.

    The driver hands such an adapter its batch and carries as single-device
    ``Tensor`` values, one per device where it holds a list, and accepts
    ``Tensor`` results back. A ModuleV3 adapter therefore builds its
    distributed inputs with :meth:`~max.tensor.Tensor.from_shard_values`
    rather than converting graph values itself.
    """


def _for_adapter(adapter: object, value: Any) -> Any:
    """Converts ``value`` to the value type ``adapter`` runs on."""
    return as_tensors(value) if isinstance(adapter, TensorAdapter) else value


def _from_adapter(adapter: object, value: Any) -> Any:
    """Converts ``value`` from the value type ``adapter`` runs on.

    The mirror of :func:`_for_adapter`: a ``TensorAdapter``'s results come
    back as Tensors, which the driver's graph ops need as graph values;
    any other adapter already runs on graph values, and converting those
    results (a mesh-distributed one among them) either no-ops or raises,
    so they pass through untouched, as they did before TensorAdapters.
    """
    return (
        as_graph_values(value) if isinstance(adapter, TensorAdapter) else value
    )


@tree.dataclass(frozen=True)
class DistributedInputs(Generic[_T]):
    """The CPU-side inputs only a ``distributed=True`` signature declares.

    They arrive together or not at all, and a model that reads one reads all
    of them: the host offset mirrors let a sharded model size its collectives
    without waiting on the device, and the splits say which rows each replica
    owns. Grouping them is what lets a single-device graph -- the unified
    EAGLE and DFlash ones -- run the same driver while declaring none.
    """

    host_input_row_offsets: _T
    host_merged_offsets: _T
    """CPU mirror of :attr:`SequentialBatch.merged_offsets`."""
    host_query_offsets: _T
    """CPU mirror of :attr:`SequentialBatch.query_offsets_per_dev`."""
    data_parallel_splits: _T
    """Per-replica batch boundaries."""


@tree.dataclass(frozen=True)
class SequentialBatch(Generic[_T, _B, _V]):
    """One spec-decode iteration's graph inputs, merged and broadcast.

    Built by the driver in phase 1 so that the target adapter, the proposer and
    the per-step loop all read the same merged offsets rather than each
    recomputing the broadcast.
    """

    tokens: _T
    input_row_offsets: _T
    draft_tokens: _T
    signal_buffers: list[_B]
    kv_collections: list[KVCacheInputsPerDevice[_T, _B]]
    draft_kv_collections: list[KVCacheInputsPerDevice[_T, _B]]
    passthrough_kv: Mapping[str, list[KVCacheInputsPerDevice[_T, _B]]]
    """Cache leaves beyond the primary pair, keyed by the model's name for them.

    The driver drives exactly one target leaf and one draft leaf: it advances
    the draft leaf's cache lengths and applies the declared decode swaps to it.
    A model whose attention is split across paired caches names the leaf the
    driver should drive as the primary one and reaches the rest through here,
    listing in :attr:`SequentialProposer.passthrough_decode_swaps` any that
    need the same ``q = 1`` retarget."""
    draft_cache_lengths: list[_T]
    """Per-device draft cache lengths for this step.

    Always equal to each :attr:`draft_kv_collections` entry's
    ``cache_lengths`` -- except for a draft that reads a cache it does not own
    (:attr:`SequentialProposer.draft_cache` is ``TARGET``), where the count is
    a RoPE position rather than a write pointer and the collections keep the
    lengths they came in with."""
    return_n_logits: _T
    distributed: DistributedInputs[_T] | None
    """The distributed-only inputs, ``None`` on a single-device graph."""
    batch_context_lengths: list[_T]
    ep_inputs: list[_V] | None
    devices: Sequence[DeviceRef]
    data_parallel_degree: int

    vision_embeddings: list[_T]
    """Per-device merged vision embeddings, empty for a text-only target.

    A vision target scatters these into the merged sequence before running
    its stack, so they reach the target adapter rather than the driver's
    phases -- which never read them."""
    vision_scatter_indices: list[_T]
    """Per-device merge positions for :attr:`vision_embeddings`."""

    merged_tokens: _T
    merged_offsets: _T
    merged_offsets_per_dev: list[_T]
    """The verify window's offsets, on every device. Stable across the loop."""

    query_offsets_per_dev: list[_T]
    """Offsets over *this* draft call's query, on every device.

    The merged offsets for step 0, which runs over the whole corrected
    sequence; a one-token-per-request ramp for steps 1..K-1. A draft that
    cross-attends into the target's cache needs both these and the stable
    :attr:`merged_offsets_per_dev`, which is why they are separate fields."""

    extra: Mapping[str, Any]
    """Graph inputs the driver carries but never reads, keyed by the model.

    A model whose signature declares inputs outside the canonical set reaches
    them from its adapters through here, rather than the driver growing a
    field per model for values none of its phases understand."""

    num_accepted: _T | None
    """How many draft tokens each request accepted, ``None`` before the accept.

    Set for the whole propose phase, so a draft can derive per-step state from
    the position it continues from, without the driver knowing what that
    state is."""

    draft_slot_ids: TensorValue | None = None
    """Which rows the autoregressive draft steps run, ``None`` on a graph
    that always drafts. Its extent is the row count: ``batch_size`` to draft,
    zero to skip. See
    :attr:`SpecDecodeInputTypeSpec.include_skippable_draft`."""

    draft_block_offsets: TensorValue | None = None
    """Runtime replacement for the draft loop's one-row-per-request offsets,
    ``None`` on a graph that always drafts. Its sequence count, one less than
    its extent, is the row count the loop propagates."""
    verify_lengths: _T | None = None
    """Each row's merged draft count, ``None`` on a graph that verifies
    a fixed prefix. A row with proposals merges its verify length; a
    no-proposal row merges all ``K`` slots on a full-width step, as the
    fixed-prefix merge does, and none on a narrower one.

    Adapters that read it gather each row's ``k_r + 1`` slots with
    :func:`gather_prefix_rows`."""

    rows_without_proposals: _T | None = None
    """Rows with no real proposal, set only on a per-row verify step.

    The selection floors these rows' survival and the accept zeroes
    their count, so both read one flag rather than each recounting."""

    merged_live_ends: _T | None = None
    """Each row's live end in the merged frame, ``None`` on other exports.

    A merge whose layout parks filler behind a row's live end needs this
    tensor where a consumer wants the row's last live row, because
    ``merged_offsets[j + 1]`` then names the span end instead."""

    prompt_chunk: _T | None = None
    """Per-row only: a host bool, whether a row brings prompt tokens, since
    narrow rows can hide a long one under the ``B * (K + 1)`` token count."""

    verify_width: DimLike | None = None
    """The step's width for the state kernels: ``K`` once any draft packs,
    0 on a context step, since every row may merge ``K`` drafts."""

    @property
    def drafts_all_rows(self) -> bool:
        """Whether every row in the batch drafts, as it always did."""
        return self.draft_slot_ids is None

    @property
    def num_draft_seqs(self) -> Dim:
        """How many sequences the draft steps run for: ``batch_size``, or 0.

        Read off the offsets rather than :attr:`draft_slot_ids`, because the
        drafter emits one row per *sequence*: the slot ids only select which
        step-0 rows seed the loop.
        """
        if self.draft_block_offsets is None:
            return self.batch_size
        return self.draft_block_offsets.shape[0] - 1

    @property
    def batch_size(self) -> Dim:
        """The batch's row count, read off the draft tokens' leading dim."""
        return self.draft_tokens.shape[0]

    @property
    def dist(self) -> DistributedInputs[_T]:
        """:attr:`distributed`, for a model that requires it.

        A sharded target or draft cannot run without the host mirrors and the
        splits, so reaching for them on a single-device graph is a wiring
        mistake rather than something to fall back from.
        """
        if self.distributed is None:
            raise ValueError(
                "this model reads the distributed spec-decode inputs, but its"
                " graph signature declares none (distributed=False)"
            )
        return self.distributed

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
        """The draft buffer's bound step width, ``0`` on a context step.

        The state kernels' width is :attr:`verify_width`.
        """
        return self.draft_tokens.shape[1]


_TargetHiddenT = TypeVar("_TargetHiddenT", contravariant=True)
"""The target's hidden-state payload.

Opaque to the driver, which passes it from the verify callable straight to
:meth:`SequentialProposer.prefill`. Contravariant because it is only ever
consumed here -- nothing on this side hands it back out.
"""


@tree.dataclass(frozen=True)
class DraftStepInput(Generic[_T]):
    """Loop-carried state between draft steps.

    Every draft in the tree threads the previous step's token and its
    per-device hidden state.
    """

    tokens: _T
    hidden: list[_T]
    reuse: list[_T] = field(default_factory=list)
    """Step 0's reused result, empty for a draft that declares no
    :attr:`SequentialProposer.reuse`."""


@tree.dataclass(frozen=True)
class Proposed(Generic[_T]):
    """One draft invocation's contribution.

    Carries the step's logits alongside the hidden state the next step
    consumes.
    """

    logits: _T | None
    """Logits over this call's query, ``None`` only alongside :attr:`token`
    or :attr:`replica_logits`."""
    hidden: list[_T]
    reuse: list[_T] = field(default_factory=list)
    """Per-device work step 0 did that every later step reuses unchanged.

    Read from the prefill only. A later step returns nothing here, because
    reusing step 0's result is the point."""

    carry: list[_T] = field(default_factory=list)
    """Step 0's hidden state, already gathered at each accepted position.

    Empty for a draft that hands back its whole verified window and lets the
    driver do the gather"""

    token: _T | None = None
    """The proposed token: step 0's for a draft that produced :attr:`carry`,
    or a later step's for a draft that picks its own argmax, in place of
    :attr:`logits`."""

    replica_logits: list[_T] | None = None
    """Each data-parallel replica's rows of :attr:`logits`, on its first
    device, in place of :attr:`logits`: what every call returns under data
    parallelism. The driver draws each replica's tokens there."""


class DecodeKVSwap(Enum):
    """A single per-step edit to the draft's ``PagedCacheValues``.

    The draft's step-0 pass runs over the whole corrected sequence, so its
    query length is whatever the merged batch holds; steps 1..K-1 run one
    token per request, ``q = 1``. ``PagedCacheValues`` carries a dispatch
    buffer for each, the ``q = 1`` one under a ``draft_`` prefix -- which
    names the shorter query length, not the draft model; the target's cache
    leaf carries a ``draft_`` variant too. Selecting between them is a
    declaration rather than an inline ``replace`` per model.
    """

    MAX_PROMPT_LENGTH_ONE = "max_prompt_length_one"
    """Set the draft cache values' ``max_prompt_length`` to one for the
    decode loop's steps, which run a single token at a time."""
    DRAFT_ATTENTION_DISPATCH_METADATA = "draft_attention_dispatch_metadata"
    """Read attention dispatch metadata from the ``draft_``-prefixed buffer,
    the one sized for ``q = 1``."""
    DRAFT_MLA_NUM_PARTITIONS = "draft_mla_num_partitions"
    """Read the MLA partition count from the ``draft_``-prefixed buffer, the
    one sized for ``q = 1``."""

    ZERO_CACHE_LENGTHS = "zero_cache_lengths"
    """Start each step's window at zero: no past to attend over.

    Applied by the driver for :attr:`DraftCache.PER_DEPTH` rather than
    declared, since it only ever means that."""


@dataclass(frozen=True)
class ReuseSpec:
    """A per-step result the draft carries beside its hidden state.

    Declaring it is what lets the driver gather and rebind the reused result
    exactly as it does the hidden carry, rather than the model threading a
    second tensor through a loop of its own. Both halves arrive together, so
    a dim without a name to gather under is unrepresentable.
    """

    dim: DimLike
    """Trailing dim of :attr:`Proposed.reuse`."""
    split_prefix: str
    """Names the gather that carries it across steps."""

    def __post_init__(self) -> None:
        if not self.split_prefix:
            raise ValueError("ReuseSpec needs a non-empty split_prefix")


@dataclass(frozen=True)
class CarryDimNames:
    """How the driver names the carried hidden state's batch dim per step."""

    prefix: str = ""
    """Names the carry dims ``{prefix}{step}_batch``.

    Empty keeps the batch's own ``batch_size`` dim, which is what a draft
    whose step output is already batch-shaped wants."""
    per_device: bool = False
    """Whether the name also carries the device index.

    Naming one dim for every device asserts the per-device carries have equal
    batch, which holds under pure TP and not under DP. A draft that can run
    under DP must name them apart."""


class DraftCache(Enum):
    """Which cache the draft writes, and so what the driver advances."""

    OWN = "own"
    """The draft has a cache of its own.

    The driver advances its lengths by the accepted count before the loop and
    by one per step, and substitutes them into the collections."""
    TARGET = "target"
    """The draft only reads the target's cache.

    It writes no KV slot, so its position stays fixed across the steps and the
    per-step advance is skipped. The accepted-count advance still runs,
    reaching the draft as :attr:`SequentialBatch.draft_cache_lengths` rather
    than being substituted into the collections, which would lengthen the
    window it attends over."""
    PER_DEPTH = "per_depth"
    """Each depth owns a cache and writes a single token into it.

    A step's window therefore starts empty rather than extending the one
    before it, so the driver zeroes the lengths instead of advancing them.
    Declaring the ownership is what selects that; a draft cannot ask for the
    zeroing and the advance at once."""


class SequentialProposer(Protocol[_TargetHiddenT, _T, _B, _V]):
    """A draft that emits one token per step, K steps deep.

    Runs on graph values unless it subclasses :class:`TensorAdapter`, in
    which case its type arguments are ``Tensor``.

    A proposer that reads :attr:`SequentialBatch.verify_lengths` on a
    per-row verify step declares ``reads_verify_lengths = True``; the
    driver refuses ``per_row_verify`` without it.

    Under data parallelism every call hands each replica its own rows'
    logits in :attr:`Proposed.replica_logits`, beside a verify that returns
    :attr:`Verified.replica_logits`, and every step keeps each replica's
    rows (:attr:`step_hidden_mode` is ``ALL``). The driver judges each
    replica's drafts and draws its next ones on the replica's first device.
    """

    hidden_dim: DimLike
    """Trailing dim of the carried hidden state, used when rebinding it."""
    reuse: ReuseSpec | None
    """The result carried beside the hidden state, or ``None`` for a draft
    with none."""
    decode_swaps: tuple[DecodeKVSwap, ...]
    """Which draft-cache fields to retarget to ``q = 1`` before the loop."""
    passthrough_decode_swaps: tuple[str, ...]
    """Which :attr:`SequentialBatch.passthrough_kv` leaves swap too.

    The primary draft leaf always takes :attr:`decode_swaps`. A paired cache
    is only sometimes symmetric."""
    draft_cache: DraftCache
    """Which cache the draft writes, and so what the driver advances."""
    split_prefix: str
    """Names the accepted-position gather and each step's draft subgraph."""
    carry_dim_names: CarryDimNames
    """How each step's carry dims are named."""
    step_hidden_mode: ReturnHiddenStates
    """``LAST_PER_DEVICE`` returns the whole batch on every device, which only
    a single replica reads; ``ALL`` returns each device's own rows, which data
    parallelism requires."""
    uses_thinking_phase: bool
    """Whether the draft's acceptance test reads ``in_thinking_phase``."""
    supports_zero_draft_rows: bool
    """Whether this draft runs on the runtime row count the driver hands it
    rather than on ``batch_size``. That count is zero on a step whose drafts
    nothing would verify. A draft without it drafts every row even where the
    schedule skips.

    TODO(SERVOPT-1610): Every draft is meant to support this. The field goes
    away once each one is written against the draft row count."""

    def prefill(
        self,
        batch: SequentialBatch[_T, _B, _V],
        tokens: _T,
        target_hidden: _TargetHiddenT,
    ) -> Proposed[_T]:
        """Runs draft step 0 over the whole target-corrected sequence."""
        ...

    def step(
        self,
        batch: SequentialBatch[_T, _B, _V],
        draft_input: DraftStepInput[_T],
        index: int,
    ) -> Proposed[_T]:
        """Runs draft step ``index`` over one token per batch element."""
        ...


def _scale_splits_by_draft(
    splits: TensorValue, num_draft_seqs: Dim
) -> TensorValue:
    """Collapses the replica boundaries to zero on a step that drafts nothing.

    A skippable step drafts every row or none, so the boundaries are either
    unchanged or all zero, read off the draft offsets' extent on the host.
    """
    drafts = ops.min(
        ops.shape_to_tensor([num_draft_seqs]),
        ops.constant(1, DType.int64, DeviceRef.CPU()),
    )
    return splits * drafts.cast(splits.dtype)


def _replica_draw_rows(batch: SequentialBatch, degree: int) -> list[DimLike]:
    """Each replica's row dim in a draft step after step 0.

    A step that skips rows draws each replica's leading ones, which are all
    its rows or none.
    """
    return [
        draft_probs_rows_name(replica)
        if batch.drafts_all_rows
        else f"draft_rows_replica_{replica}"
        for replica in range(degree)
    ]


def _replica_leading_rows(
    values: Sequence[TensorValue],
    splits: TensorValue,
    tp_degree: int,
    out_dims: Sequence[DimLike],
) -> list[TensorValue]:
    """Keeps the leading rows each replica's boundaries say it holds.

    ``values`` holds one entry per device, each carrying its replica's rows,
    and devices are replica-major, ``tp_degree`` to a replica. Entry ``i`` is
    cut to ``splits[r + 1] - splits[r]`` rows for its replica ``r`` and named
    ``out_dims[i]``.
    """
    selected = []
    for i, value in enumerate(values):
        replica = i // tp_degree
        count = splits[replica + 1] - splits[replica]
        selected.append(
            ops.slice_tensor(value, [(slice(0, count), out_dims[i])])
        )
    return selected


def gather_variable_rows(
    h: Tensor,
    input_row_offsets: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
) -> tuple[Tensor, Tensor]:
    """Gathers each request's last ``return_n_logits`` rows of ``h``.

    Also returns their offsets, ``return_n_logits`` apart, matching the
    graph-API ``deepseek_logits_postprocess``. Under data parallelism
    :func:`replica_variable_rows` gathers each replica's rows instead.
    """
    variable_h = _gather_last_n_rows(
        h, input_row_offsets, return_n_logits, mesh
    )
    return variable_h, variable_row_offsets(variable_h, return_n_logits, mesh)


def replica_variable_rows(
    h: Tensor,
    input_row_offsets: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
) -> Tensor:
    """:func:`gather_variable_rows`'s rows, each replica's own on its devices.

    Under data parallelism each replica gathers its rows from its own rows,
    in its local frame, and keeps them: a head that hands each replica its
    own logits joins them itself, as
    :func:`~max.nn.common_layers.lm_head.vocab_parallel_logits` does.
    """
    return _gather_last_n_rows(h, input_row_offsets, return_n_logits, mesh)


def _mesh_range(
    start: TensorValueLike,
    stop: TensorValueLike,
    step: int,
    out_dim: str,
    mesh: DeviceMesh,
) -> Tensor:
    """Builds ``range(start, stop, step)`` in ``int64`` on the mesh.

    Built on one device and broadcast: per-device ranges that share the
    symbolic ``out_dim`` trip a cross-device rebind.
    """
    values = F.range(
        start,
        stop,
        step,
        out_dim=out_dim,
        dtype=DType.int64,
        device=mesh.devices[0],
    )
    if mesh.num_devices > 1:
        return F.distributed_broadcast(values, mesh)
    return values.to(mesh)


def _gather_last_n_rows(
    h: Tensor,
    input_row_offsets: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
) -> Tensor:
    n_range = _mesh_range(
        return_n_logits[0], 0, -1, "return_n_logits_range", mesh
    )

    def _body(
        h: TensorValue, offsets: TensorValue, n_range: TensorValue
    ) -> TensorValue:
        rows = ops.unsqueeze(offsets[1:], -1) - n_range
        return ops.gather(h, ops.reshape(rows, (-1,)), axis=0)

    # The rule-less body gathers each device's own rows.
    return F.functional(_body)(h, input_row_offsets, n_range).rebind_mapping(
        h.mapping
    )


def gather_prefix_rows(
    h: Tensor,
    input_row_offsets: Tensor,
    verify_lengths: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
    live_ends: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gathers each row's verify prefix: ``k_r + 1`` rows, ``n`` slots wide.

    ``verify_lengths`` holds each row's ``k_r``, the drafts the target
    verifies.

    Row r's slot t reads merged row ``end_r - (k_r + 1) + min(t, k_r)``;
    slots past ``k_r`` repeat the row's last real row, because the
    sampler reads a fixed ``[B, K + 1]`` block whose trailing slots hold
    placeholder drafts that always reject. Also returns the offsets the
    fixed-width block needs, ``return_n_logits`` apart.

    ``end_r`` is the row's live end, ``live_ends[r]`` when the merge's
    layout can park filler behind it and the span end
    ``input_row_offsets[r + 1]`` otherwise.

    ``verify_lengths`` must already sit on ``mesh`` (see
    :func:`mesh_verify_lengths`): the rule-less body runs on every
    device, so a single-device tensor is unreadable on the others.
    ``live_ends``, when given, must sit on ``mesh`` the same way. Under
    data parallelism :func:`replica_verify_prefix` gathers each replica's
    prefixes instead.
    """
    variable_h = _gather_prefix_rows(
        h,
        input_row_offsets,
        verify_lengths,
        return_n_logits,
        mesh,
        live_ends=live_ends,
    )
    return variable_h, variable_row_offsets(variable_h, return_n_logits, mesh)


def _gather_prefix_rows(
    h: Tensor,
    input_row_offsets: Tensor,
    verify_lengths: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
    live_ends: Tensor | None = None,
) -> Tensor:
    n = return_n_logits[0]
    t_range = _mesh_range(0, n, 1, "return_n_logits_range", mesh)

    def _body(
        h: TensorValue,
        offsets: TensorValue,
        lengths: TensorValue,
        t_range: TensorValue,
    ) -> TensorValue:
        ends = ops.cast(ops.unsqueeze(offsets[1:], -1), DType.int64)
        # The offsets' extent and the lengths agree at runtime; the symbolic
        # dims do not, so rebind before the elementwise ops.
        ends = ends.rebind(lengths.shape + [1])
        k = ops.cast(ops.unsqueeze(lengths, -1), DType.int64)
        return ops.gather(
            h, prefix_row_indices(ends - (k + 1), k, t_range), axis=0
        )

    def _body_live(
        h: TensorValue,
        ends: TensorValue,
        lengths: TensorValue,
        t_range: TensorValue,
    ) -> TensorValue:
        live = ops.cast(ops.unsqueeze(ends, -1), DType.int64)
        live = live.rebind(lengths.shape + [1])
        k = ops.cast(ops.unsqueeze(lengths, -1), DType.int64)
        return ops.gather(
            h, prefix_row_indices(live - (k + 1), k, t_range), axis=0
        )

    # The rule-less body gathers each device's own rows.
    if live_ends is None:
        return F.functional(_body)(
            h, input_row_offsets, verify_lengths, t_range
        ).rebind_mapping(h.mapping)
    return F.functional(_body_live)(
        h, live_ends, verify_lengths, t_range
    ).rebind_mapping(h.mapping)


def slice_requests(
    t: Tensor,
    data_parallel_splits: Tensor,
    mapping: DeviceMapping,
    prefix: str,
    group_size: int = 1,
) -> Tensor:
    """Slices a replicated per-request tensor into each rank's requests.

    ``t`` is ``[batch, ...]`` over the DP mesh; rank ``r`` keeps rows
    ``[splits[r], splits[r + 1])`` -- the same request ranges the token
    split uses, cut from its own replicated copy. ``group_size``
    consecutive devices form one replica, so rank ``r`` belongs to
    replica ``r // group_size`` and slices that replica's range.
    """
    splits = TensorValue(data_parallel_splits)
    shards = []
    for r, shard in enumerate(t.local_shards):
        replica = r // group_size
        shards.append(
            ops.slice_tensor(
                TensorValue(shard),
                [
                    (
                        slice(splits[replica], splits[replica + 1]),
                        f"{prefix}_requests_r{r}",
                    ),
                    ...,
                ],
            )
        )
    return Tensor.from_shard_values(shards, mapping)


def gather_verify_prefix(
    h: Tensor,
    input_row_offsets: Tensor,
    verify_lengths: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
    live_ends: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gathers each row's verify prefix from the driver's lengths.

    Places ``verify_lengths`` with :func:`mesh_verify_lengths`, then
    gathers with :func:`gather_prefix_rows`. ``live_ends``, when given,
    must already sit on ``mesh``, like ``input_row_offsets``. Under data
    parallelism :func:`replica_verify_prefix` gathers each replica's
    prefixes instead.
    """
    lengths = mesh_verify_lengths(verify_lengths, None, mesh, 1)
    return gather_prefix_rows(
        h,
        input_row_offsets,
        lengths,
        return_n_logits,
        mesh,
        live_ends=live_ends,
    )


def replica_verify_prefix(
    h: Tensor,
    input_row_offsets: Tensor,
    verify_lengths: Tensor,
    data_parallel_splits: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
    data_parallel_degree: int,
    live_ends: Tensor | None = None,
) -> Tensor:
    """:func:`gather_verify_prefix`'s rows, each replica's own on its devices.

    Under data parallelism each replica gathers its rows' prefixes from its
    own rows, in its local frame, and keeps them: a head that hands each
    replica its own logits joins them itself, as
    :func:`~max.nn.common_layers.lm_head.vocab_parallel_logits` does.
    """
    lengths = mesh_verify_lengths(
        verify_lengths, data_parallel_splits, mesh, data_parallel_degree
    )
    return _gather_prefix_rows(
        h,
        input_row_offsets,
        lengths,
        return_n_logits,
        mesh,
        live_ends=live_ends,
    )


def gather_verify_or_tail(
    h: Tensor,
    input_row_offsets: Tensor,
    return_n_logits: Tensor,
    mesh: DeviceMesh,
    verify_lengths: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gathers each row's verify rows: its own prefix, or its tail.

    A per-row window holds only the row's first ``k_r`` drafts, so with
    lengths the gather reads each row's own prefix, not its tail; without
    them every row keeps its last ``return_n_logits`` rows. Under data
    parallelism a route gathers with :func:`replica_verify_prefix` instead.
    """
    if verify_lengths is None:
        return gather_variable_rows(h, input_row_offsets, return_n_logits, mesh)
    return gather_verify_prefix(
        h, input_row_offsets, verify_lengths, return_n_logits, mesh
    )


def mesh_verify_lengths(
    verify_lengths: Tensor,
    data_parallel_splits: Tensor | None,
    mesh: DeviceMesh,
    data_parallel_degree: int,
) -> Tensor:
    """Places the driver's global verify lengths on the model's mesh.

    The lengths arrive on one device, which a multi-device mesh's
    rule-less gather cannot read, so they broadcast onto the mesh
    first. Under data parallelism each replica then keeps only its own
    requests, cut from its own replicated copy.
    """
    lengths = F.distributed_broadcast(verify_lengths, mesh)
    if data_parallel_degree > 1:
        assert data_parallel_splits is not None
        placement = tuple(
            Sharded(0) if name == DP else Replicated()
            for name in mesh.axis_names
        )
        lengths = slice_requests(
            lengths,
            data_parallel_splits,
            DeviceMapping(mesh, placement),
            "verify_lengths",
            group_size=replica_size(mesh),
        )
    return lengths


def variable_row_offsets(
    variable_h: Tensor, return_n_logits: Tensor, mesh: DeviceMesh
) -> Tensor:
    """Returns where each request's block of ``variable_h`` starts.

    Each block is ``return_n_logits`` rows. The offsets sit on the first
    device.
    """
    return F.range(
        0,
        F.shape_to_tensor(variable_h.shape)[0] + return_n_logits[0],
        return_n_logits[0],
        out_dim="logit_offsets",
        dtype=DType.int64,
        device=mesh.devices[0],
    )


_VerifiedHiddenT = TypeVar("_VerifiedHiddenT")
"""The hidden-state payload a wrapped verify returns."""


def tensor_compat_verify(
    verify: Callable[
        [SequentialBatch[Tensor, Tensor, Tensor]],
        Verified[_VerifiedHiddenT, Tensor],
    ],
) -> Callable[[SequentialBatch], Verified[_VerifiedHiddenT]]:
    """Adapts a verify that runs on experimental ``Tensor`` values.

    The driver hands its verify callable graph values; the returned callable
    passes ``verify`` its batch as single-device ``Tensor`` values and converts
    the result back.

    Args:
        verify: The target's verify, reading and returning ``Tensor`` values.

    Returns:
        A verify callable the driver accepts.
    """

    def on_graph_values(batch: SequentialBatch) -> Verified[_VerifiedHiddenT]:
        verified: Verified[_VerifiedHiddenT] = as_graph_values(
            verify(as_tensors(batch))
        )
        return verified

    return on_graph_values


def _reads_verify_lengths(proposer: object) -> bool:
    """Whether the proposer consumes per-row verify lengths.

    Most proposers never declare it, so absence reads as False.
    """
    return getattr(proposer, "reads_verify_lengths", False)


class SequentialDriver(
    SpecDecodeGraphSignature, Module, Generic[_TargetHiddenT]
):
    """Drives the sequential speculative-decoding loop.

    Each iteration runs merge, verify, mask, accept, shift, propose,
    and pack.
    """

    def __init__(
        self,
        verify: Callable[[SequentialBatch], Verified[_TargetHiddenT]],
        proposer: SequentialProposer[_TargetHiddenT]
        | SequentialProposer[Any, Tensor, Tensor, Tensor],
        *,
        target_model: Module | ModuleV3[..., Any],
        draft_model: Module | ModuleV3[..., Any],
        input_spec: SpecDecodeInputTypeSpec,
        speculative_config: SpeculativeConfig | None = None,
        enable_structured_output: bool = False,
        use_greedy_acceptance: bool = False,
        num_draft_steps: int | None = None,
        vocab_size: int | None = None,
        ep_input_types: Sequence[TensorType | BufferType] = (),
        trailing_input_types: Sequence[TensorType | BufferType] = (),
        hisparse_input_types: Sequence[TensorType | BufferType] = (),
        fold_index_glue: bool = False,
    ) -> None:
        super().__init__()
        self._verify = verify
        self._ep_input_types = tuple(ep_input_types)
        self._trailing_input_types = tuple(trailing_input_types)
        self._hisparse_input_types = tuple(hisparse_input_types)
        self._proposer = proposer
        draft_proposal: Literal["argmax", "sampled"] = (
            speculative_config.draft_proposal
            if speculative_config is not None
            else "argmax"
        )
        self._draft_proposal = draft_proposal
        self._vocab_size = vocab_size
        self._input_spec = replace(
            input_spec,
            include_in_thinking_phase=proposer.uses_thinking_phase,
            enable_structured_output=enable_structured_output,
            include_skippable_draft=declares_skippable_draft(
                speculative_config
            ),
        )
        # Head-free scores are the only score source, and a per-row verify is
        # the only consumer, so they ride that flag.
        self._head_free_scores = (
            speculative_config.per_row_verify
            if speculative_config is not None
            else False
        )
        if speculative_config is not None:
            speculative_config.check_acceptance()
            if speculative_config.per_row_verify and not (
                _reads_verify_lengths(proposer)
            ):
                raise ValueError(
                    f"{type(proposer).__name__} does not declare"
                    " reads_verify_lengths, so it cannot run the"
                    " per-row verify the config asks for"
                )
            if speculative_config.draft_score_source == "head":
                raise ValueError(
                    "draft_score_source='head' needs a draft that mounts a"
                    " confidence head; the sequential driver scores its"
                    " drafts head-free"
                )
        self._skips_draft_rows = proposer.supports_zero_draft_rows
        if draft_proposal == "sampled":
            # Declares the draft_probs_full input, which only this mode reads.
            self._input_spec = replace(
                self._input_spec,
                enable_sampled_draft_proposal=True,
                vocab_size=vocab_size,
            )
        # Both come off the spec, so signature and loop share one device set.
        self.devices = self._input_spec.devices
        self.data_parallel_degree = self._input_spec.data_parallel_degree
        self.enable_structured_output = enable_structured_output
        # Under data parallelism each replica's drafts are judged and drawn
        # on its first device, and a sampled draft keeps each replica's
        # distributions there between steps.
        self._replica_heads = self.data_parallel_degree > 1
        self._replica_probs = (
            self._replica_heads and draft_proposal == "sampled"
        )
        if self._replica_probs:
            self._input_spec = replace(
                self._input_spec,
                draft_probs_replicas=self.data_parallel_degree,
            )
            # Checks the spec here, so a spec that cannot carry each
            # replica's distributions fails at construction, not in
            # build_signature.
            replica_leader_devices(self._input_spec)

        # The contradictions the declarations cannot rule out, being between
        # a proposer's flags and how the driver was built.
        if (
            self.data_parallel_degree > 1
            and not proposer.carry_dim_names.per_device
        ):
            raise ValueError(
                f"{type(proposer).__name__} names one carry dim for every"
                " device, which asserts the replicas hold equal batch, but the"
                f" driver was built for data_parallel_degree="
                f"{self.data_parallel_degree}. Set"
                " CarryDimNames(per_device=True)."
            )
        if (
            self.data_parallel_degree > 1
            and proposer.step_hidden_mode is not ReturnHiddenStates.ALL
        ):
            raise ValueError(
                f"{type(proposer).__name__} returns each step's hidden state"
                f" as {proposer.step_hidden_mode.value}, but under"
                f" data_parallel_degree={self.data_parallel_degree} every"
                " step keeps each replica's own rows on its devices"
                " (ReturnHiddenStates.ALL)."
            )

        # A draft whose depth count comes from the checkpoint passes it
        # explicitly.
        self.num_draft_steps = (
            num_draft_steps
            if num_draft_steps is not None
            else (
                speculative_config.num_speculative_tokens
                if speculative_config is not None
                and speculative_config.num_speculative_tokens is not None
                else 1
            )
        )

        if speculative_config is not None and speculative_config.per_row_verify:
            # The skippable-draft loop shrinks its rows at runtime, which
            # the per-row merge's static K rebind cannot follow.
            if self._input_spec.include_skippable_draft:
                raise ValueError(
                    "per_row_verify cannot be combined with a"
                    " skippable-draft graph"
                )
            if self._input_spec.host_token_domain:
                raise ValueError(
                    "per_row_verify cannot be combined with a host token domain"
                )
            self._input_spec = replace(
                self._input_spec,
                include_per_row_verify=True,
                num_draft_positions=self.num_draft_steps,
            )
        elif input_spec.include_per_row_verify:
            raise ValueError(
                "include_per_row_verify requires per_row_verify in the config"
            )

        if use_greedy_acceptance and speculative_config is not None:
            if speculative_config.use_relaxed_acceptance_for_thinking:
                raise ValueError(
                    "use_greedy_acceptance is incompatible with "
                    "use_relaxed_acceptance_for_thinking"
                )
            if speculative_config.synthetic_acceptance_rate is not None:
                raise ValueError(
                    "use_greedy_acceptance is incompatible with "
                    "synthetic_acceptance_rate"
                )

        if draft_proposal == "sampled":
            if vocab_size is None:
                raise ValueError(
                    f"{type(self).__name__} does not support"
                    " draft_proposal='sampled': it does not pass SequentialDriver"
                    " the target vocab_size, which draft_probs_full's trailing"
                    " dim needs statically"
                )
            if use_greedy_acceptance:
                raise ValueError(
                    "draft_proposal='sampled' is incompatible with "
                    "use_greedy_acceptance"
                )
            if speculative_config is not None:
                if speculative_config.use_relaxed_acceptance_for_thinking:
                    raise ValueError(
                        "draft_proposal='sampled' is incompatible with "
                        "use_relaxed_acceptance_for_thinking"
                    )

        # Relaxed acceptance is the in-thinking-phase feature; a proposer that
        # does not bind that flag cannot use it.
        relaxed_topk: int | None = None
        relaxed_delta: float | None = None
        if (
            proposer.uses_thinking_phase
            and speculative_config is not None
            and speculative_config.use_relaxed_acceptance_for_thinking
        ):
            relaxed_topk = speculative_config.relaxed_topk
            relaxed_delta = speculative_config.relaxed_delta

        self.acceptance_sampler = AcceptanceSampler(
            synthetic_acceptance_rate=(
                speculative_config.synthetic_acceptance_rate
                if speculative_config
                else None
            ),
            num_draft_steps=self.num_draft_steps,
            use_stochastic=not use_greedy_acceptance,
            relaxed_topk=relaxed_topk,
            relaxed_delta=relaxed_delta,
            draft_proposal=draft_proposal,
            vocab_size=vocab_size,
            fold_index_glue=fold_index_glue,
            synthetic_acceptance_schedule=(
                speculative_config.synthetic_acceptance_schedule
                if speculative_config
                else "geometric"
            ),
        )
        # Registered under the names the hand-written modules used, so the
        # state_dict keys and the weights registry are unchanged.
        self.target = target_model
        self.merger = RaggedTokenMerger(self.devices[0])
        self.draft = draft_model

    def __call__(
        self,
        tokens: TensorLike,
        input_row_offsets: TensorLike,
        draft_tokens: TensorLike,
        *,
        kv_collections: Sequence[
            KVCacheInputsPerDevice[TensorLike, BufferLike]
        ],
        return_n_logits: TensorLike,
        signal_buffers: Sequence[BufferLike] | None = None,
        host_input_row_offsets: TensorLike | None = None,
        data_parallel_splits: TensorLike | None = None,
        batch_context_lengths: Sequence[TensorLike] | None = None,
        seed: TensorLike,
        temperature: TensorLike,
        top_k: TensorLike,
        max_k: TensorLike,
        top_p: TensorLike,
        min_top_p: TensorLike,
        in_thinking_phase: TensorLike | None = None,
        ep_inputs: Sequence[Value[Any] | Tensor] | None = None,
        draft_kv_collections: Sequence[
            KVCacheInputsPerDevice[TensorLike, BufferLike]
        ]
        | None = None,
        passthrough_kv: Mapping[
            str, Sequence[KVCacheInputsPerDevice[TensorLike, BufferLike]]
        ]
        | None = None,
        vision_embeddings: Sequence[TensorLike] | None = None,
        vision_scatter_indices: Sequence[TensorLike] | None = None,
        pinned_bitmask: TensorLike | None = None,
        wait_payload: BufferLike | None = None,
        device_bitmask_scratch: BufferLike | None = None,
        extra: Mapping[str, Any] | None = None,
        draft_probs_full: TensorLike | None = None,
        draft_probs_replicas: Sequence[TensorLike] | None = None,
        penalties: LogitPenalties | None = None,
        draft_slot_ids: TensorLike | None = None,
        draft_block_offsets: TensorLike | None = None,
        draft_scores: TensorLike | None = None,
        draft_score_coeffs: TensorLike | None = None,
    ) -> tuple[TensorLike, ...]:
        """Runs one spec-decode iteration: verify K drafts, propose K more.

        Takes either graph values or single-device experimental ``Tensor``
        values, one per device wherever an argument is a list, and returns
        the outputs as the same type.

        Args:
            tokens: 1-D ragged prompt token IDs ``[total_seq_len]``; segment
                boundaries come from ``input_row_offsets``.
            input_row_offsets: ``[batch + 1]`` exclusive prefix sum of the
                per-request sequence lengths, on device 0.
            draft_tokens: ``[batch, K]`` proposals from the previous iteration.
            kv_collections: Per-device target caches.
            return_n_logits: How many tokens of logits the target returns.
            signal_buffers: One buffer per device for collective signaling;
                None on a single-device graph, which declares none. A
                ``Tensor`` caller may omit them: the driver then uses the
                current realization context's, which is where a ModuleV3
                trace keeps them.
            host_input_row_offsets: CPU mirror of ``input_row_offsets``, used
                to compute the merged offsets without a device sync. None
                unless the signature is distributed, along with the two below.
            data_parallel_splits: Per-replica batch boundaries, on CPU.
            batch_context_lengths: Per-device cache-length tensors.
            seed: Per-row RNG seed for the acceptance sampler.
            temperature: Per-row sampling temperature.
            top_k: Per-row top-k cutoff.
            max_k: The batch-wide maximum of ``top_k``, or ``-1`` if any
                row has no top-k limit, on CPU.
            top_p: Per-row nucleus cutoff.
            min_top_p: The batch-wide minimum of ``top_p``, on CPU.
            in_thinking_phase: Per-row flag enabling relaxed acceptance;
                ignored by proposers that do not declare it.
            ep_inputs: Expert-parallel collective inputs, or None.
            draft_kv_collections: Per-device draft caches.
            passthrough_kv: Cache leaves beyond the primary pair, keyed by name.
            vision_embeddings: Per-device merged vision embeddings; only a
                vision target reads them.
            vision_scatter_indices: Merge positions for the above.
            pinned_bitmask: Structured-output bitmask staged on the host.
            wait_payload: Host-side gate for the bitmask transfer.
            device_bitmask_scratch: Device buffer the bitmask lands in.
            extra: This model's own graph inputs, reaching its adapters
                through :attr:`SequentialBatch.extra` untouched.
            draft_probs_full: ``[batch, K, vocab_size]`` distributions the
                previous iteration's draft drew its proposals from. Required
                iff the driver was built with ``draft_proposal="sampled"``
                and judges the whole batch on device 0.
            draft_probs_replicas: The same distributions as one
                ``[replica rows, K, vocab_size]`` tensor per replica, on that
                replica's first device. Required iff the driver was built
                with ``draft_proposal="sampled"`` and judges each replica's
                drafts on its first device.
            penalties: Presence/frequency penalties applied to the verified
                logits before acceptance, or None.
            draft_slot_ids: Which step-0 rows seed the draft loop, as the
                tensor's extent. An empty one skips every step past step 0.
                Declared only under ``include_skippable_draft``, and taken
                from :meth:`decode_inputs` when not passed.
            draft_block_offsets: Runtime row offsets for the draft steps,
                paired with ``draft_slot_ids``.
            draft_scores: The previous step's per-draft scores, which a
                per-row verify chooses each row's verified prefix from.
                Declared only under ``include_per_row_verify``, and taken
                from :meth:`decode_inputs` when not passed.
            draft_score_coeffs: The host-fitted calibrator coefficients
                over the draft positions, paired with ``draft_scores``.

        Returns:
            ``(num_accepted, next_tokens, next_draft_tokens)``, plus the
            drafts' head-free scores and each row's ``verify_lengths``
            under a per-row verify (before the distributions), and
            ``next_draft_probs_full``, or one such tensor per replica, under
            ``draft_proposal="sampled"``.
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
                    return_n_logits=return_n_logits,
                    signal_buffers=list(signals) if signals else None,
                    host_input_row_offsets=host_input_row_offsets,
                    data_parallel_splits=data_parallel_splits,
                    batch_context_lengths=list(batch_context_lengths or []),
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    max_k=max_k,
                    top_p=top_p,
                    min_top_p=min_top_p,
                    in_thinking_phase=in_thinking_phase,
                    ep_inputs=list(ep_inputs) if ep_inputs else None,
                    draft_kv_collections=list(draft_kv_collections)
                    if draft_kv_collections is not None
                    else None,
                    passthrough_kv={
                        name: list(leaf)
                        for name, leaf in (passthrough_kv or {}).items()
                    },
                    vision_embeddings=list(vision_embeddings or []),
                    vision_scatter_indices=list(vision_scatter_indices or []),
                    pinned_bitmask=pinned_bitmask,
                    wait_payload=wait_payload,
                    device_bitmask_scratch=device_bitmask_scratch,
                    extra=dict(extra or {}),
                    draft_probs_full=draft_probs_full,
                    draft_probs_replicas=(
                        list(draft_probs_replicas)
                        if draft_probs_replicas
                        else None
                    ),
                    penalties=penalties,
                    draft_slot_ids=draft_slot_ids,
                    draft_block_offsets=draft_block_offsets,
                    draft_scores=draft_scores,
                    draft_score_coeffs=draft_score_coeffs,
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
        *,
        kv_collections: list[PagedCacheValues],
        return_n_logits: TensorValue,
        signal_buffers: list[BufferValue] | None = None,
        host_input_row_offsets: TensorValue | None = None,
        data_parallel_splits: TensorValue | None = None,
        batch_context_lengths: list[TensorValue] | None = None,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        max_k: TensorValue,
        top_p: TensorValue,
        min_top_p: TensorValue,
        in_thinking_phase: TensorValue | None = None,
        ep_inputs: list[Value[Any]] | None = None,
        draft_kv_collections: list[PagedCacheValues] | None = None,
        passthrough_kv: Mapping[str, list[PagedCacheValues]] | None = None,
        vision_embeddings: list[TensorValue] | None = None,
        vision_scatter_indices: list[TensorValue] | None = None,
        pinned_bitmask: TensorValue | None = None,
        wait_payload: BufferValue | None = None,
        device_bitmask_scratch: BufferValue | None = None,
        extra: Mapping[str, Any] | None = None,
        draft_probs_full: TensorValue | None = None,
        draft_probs_replicas: list[TensorValue] | None = None,
        penalties: LogitPenalties | None = None,
        draft_slot_ids: TensorValue | None = None,
        draft_block_offsets: TensorValue | None = None,
        draft_scores: TensorValue | None = None,
        draft_score_coeffs: TensorValue | None = None,
    ) -> tuple[TensorValue, ...]:
        """Runs one spec-decode iteration on graph values."""
        draft_slot_ids, draft_block_offsets = self._draft_rows(
            draft_slot_ids, draft_block_offsets
        )
        if not self._skips_draft_rows:
            # The pipeline binds the row inputs whenever the schedule can
            # skip, whatever the draft. This graph cannot run it on fewer
            # rows, so it leaves them unread and drafts every row.
            draft_slot_ids = draft_block_offsets = None
        sampled = self._draft_proposal == "sampled"
        if (draft_probs_full is not None) != (
            sampled and not self._replica_probs
        ):
            raise ValueError(
                "draft_probs_full is required iff the driver was built with"
                " draft_proposal='sampled' and judges the whole batch on"
                f" device 0 (got draft_proposal='{self._draft_proposal}',"
                " draft_probs_full="
                f"{'a tensor' if draft_probs_full is not None else 'None'})"
            )
        if (draft_probs_replicas is not None) != self._replica_probs:
            raise ValueError(
                "draft_probs_replicas is required iff the driver was built"
                " with draft_proposal='sampled' and judges each replica's"
                " drafts on its first device"
            )
        if penalties is not None and self._replica_heads:
            raise ValueError(
                "logit penalties need data_parallel_degree=1: under data"
                " parallelism the driver judges each replica's drafts on its"
                " first device, and the penalty rows are the whole batch's"
            )
        draft_scores, draft_score_coeffs = self._per_row_verify(
            draft_scores, draft_score_coeffs
        )
        with Graph.current.profile_scope(
            "target_forward", color=ProfileScopeColor.ORANGE
        ):
            signals = signal_buffers or []
            verify_lengths: TensorValue | None = None
            no_proposals: TensorValue | None = None
            merged_live_ends: TensorValue | None = None
            anchor_splits: TensorValue | None = None
            prompt_chunk: TensorValue | None = None
            packed: Dim | None = None
            verify_width: Dim | None = None
            if self._input_spec.include_per_row_verify:
                assert draft_scores is not None
                assert draft_score_coeffs is not None
                # The drafts row stays symbolic: the sampler rebinds it to
                # `num_steps`, which a step narrower than K binds differently.
                draft_tokens = draft_tokens.rebind(["batch_size", "num_steps"])
                # The verify width is a runtime input, so the packed budget
                # has no build-time Dim; one host range supplies it.
                packed_range = ops.range(
                    start=0,
                    stop=(
                        _shape_to_scalar(
                            draft_tokens.shape[0],
                            DeviceRef.CPU(),
                            DType.int64,
                        )
                        * (return_n_logits[0] - 1)
                    ),
                    out_dim="verify_budget",
                    device=DeviceRef.CPU(),
                    dtype=DType.int64,
                )
                packed = packed_range.shape[0]
                # A row may merge K drafts however narrow the step, so the
                # state kernels read K once any draft packs and 0 otherwise.
                host_packed = _shape_to_scalar(
                    packed, DeviceRef.CPU(), DType.int64
                )
                verify_width = ops.range(
                    start=0,
                    stop=ops.where(
                        host_packed > 0,
                        ops.constant(
                            self.num_draft_steps,
                            DType.int64,
                            DeviceRef.CPU(),
                        ),
                        ops.constant(0, DType.int64, DeviceRef.CPU()),
                    ),
                    out_dim="verify_draft_width",
                    device=DeviceRef.CPU(),
                    dtype=DType.int64,
                ).shape[0]
                w = _shape_to_scalar(packed, self.devices[0], DType.int32) // (
                    _shape_to_scalar(
                        draft_tokens.shape[0], self.devices[0], DType.int32
                    )
                )
                no_proposals = rows_without_proposals(
                    draft_tokens,
                    draft_tokens.shape[1],
                    self.devices[0],
                    padded=True,
                )
                survival = floored_survival(
                    draft_scores, draft_score_coeffs, no_proposals
                )
                verify_lengths = select_replica_verify_lengths(
                    survival,
                    w,
                    data_parallel_splits,
                )
                # A no-proposal prompt row on a full-width step merges all
                # K filler slots, so its prompt token commits.
                verify_lengths = merged_draft_counts(
                    verify_lengths,
                    no_proposals,
                    w,
                    self.num_draft_steps,
                )
                # A decode row brings one token before its drafts; the
                # host flag says so without reading the token count.
                prompt_chunk = _shape_to_scalar(
                    tokens.shape[0], DeviceRef.CPU()
                ) > _shape_to_scalar(draft_tokens.shape[0], DeviceRef.CPU())
                # One replica keeps the compacted merge, so a DP1 graph is
                # unchanged; more anchor each replica at its mirror slot.
                anchor_splits = (
                    data_parallel_splits
                    if self.data_parallel_degree > 1
                    else None
                )
                merged_tokens, merged_offsets, merged_live_ends = (
                    merge_draft_prefixes(
                        tokens,
                        input_row_offsets,
                        draft_tokens,
                        verify_lengths,
                        packed,
                        anchor_splits,
                    )
                )
                merged_tokens = ops.rebind(merged_tokens, ["merged_seq_len"])
                merged_offsets = ops.rebind(
                    merged_offsets, ["input_row_offsets_len"]
                )
                # Lengths sum to at most B_r * w: anchoring meets the mirror at
                # each replica boundary; one replica's underspend is a tail.
                host_merged_offsets = (
                    compute_host_merged_offsets(
                        host_input_row_offsets, return_n_logits[0] - 1
                    )
                    if host_input_row_offsets is not None
                    else None
                )
            else:
                merged_tokens, merged_offsets, host_merged_offsets = (
                    merge_tokens_and_host_offsets(
                        self.merger,
                        tokens,
                        input_row_offsets,
                        draft_tokens,
                        host_input_row_offsets,
                    )
                )

            distributed: DistributedInputs | None = None
            if self._input_spec.distributed:
                if (
                    host_input_row_offsets is None
                    or data_parallel_splits is None
                ):
                    raise ValueError(
                        "a distributed spec-decode graph must pass"
                        " host_input_row_offsets and data_parallel_splits"
                    )
                assert host_merged_offsets is not None
                distributed = DistributedInputs(
                    host_input_row_offsets=host_input_row_offsets,
                    host_merged_offsets=host_merged_offsets,
                    host_query_offsets=host_merged_offsets,
                    data_parallel_splits=data_parallel_splits,
                )

            # Broadcast merged_offsets once and reuse the per-device list for
            # target, draft step 0 and the accept-position gather, rather than
            # each running the broadcast itself.
            merged_offsets_per_dev = broadcast_per_device(
                merged_offsets, signals, len(self.devices)
            )

            assert draft_kv_collections is not None
            batch = SequentialBatch(
                tokens=tokens,
                input_row_offsets=input_row_offsets,
                draft_tokens=draft_tokens,
                signal_buffers=signals,
                kv_collections=kv_collections,
                draft_kv_collections=draft_kv_collections,
                passthrough_kv=passthrough_kv or {},
                draft_cache_lengths=[
                    kv.cache_lengths for kv in draft_kv_collections
                ],
                # A per-row adapter reads a static K + 1 slots; slot t of row
                # r reads the row's prefix slot min(t, k_r).
                return_n_logits=(
                    ops.constant(
                        self.num_draft_steps + 1, DType.int64, DeviceRef.CPU()
                    ).broadcast_to([1])
                    if verify_lengths is not None
                    else return_n_logits
                ),
                distributed=distributed,
                batch_context_lengths=batch_context_lengths or [],
                ep_inputs=ep_inputs,
                devices=self.devices,
                data_parallel_degree=self.data_parallel_degree,
                merged_tokens=merged_tokens,
                merged_offsets=merged_offsets,
                merged_offsets_per_dev=merged_offsets_per_dev,
                query_offsets_per_dev=merged_offsets_per_dev,
                vision_embeddings=vision_embeddings or [],
                vision_scatter_indices=vision_scatter_indices or [],
                extra=extra or {},
                num_accepted=None,
                draft_slot_ids=draft_slot_ids,
                draft_block_offsets=draft_block_offsets,
                verify_lengths=verify_lengths,
                rows_without_proposals=no_proposals,
                merged_live_ends=merged_live_ends,
                prompt_chunk=prompt_chunk,
                verify_width=verify_width,
            )

            verified = self._verify(batch)

        with Graph.current.profile_scope(
            "verify_and_sample", color=ProfileScopeColor.ORANGE
        ):
            effective_bitmasks = apply_overlap_bitmask(
                pinned_bitmask,
                wait_payload,
                device_bitmask_scratch,
                num_steps=batch.num_draft_tokens,
                device=batch.device0,
            )

            # Both verdicts draw per row, so the full ``[batch_size]`` tensor
            # goes through whole. The argmax verdict *is* a draw from the
            # truncated target distribution -- acceptance is "the draft token
            # equals the sample" -- so the seed picks the committed token at
            # every position; the sampled verdict keys its accept coin per
            # request and draft position. Slicing to row 0 here would put the
            # batch back on one request's key.
            if verified.verdict is not None:
                num_accepted, recovered, bonus = self._take_target_verdict(
                    verified.verdict,
                    constrained=effective_bitmasks is not None
                    or penalties is not None
                    or verify_lengths is not None,
                )
            elif self._replica_heads:
                assert verified.replica_logits is not None, (
                    "under data parallelism a verify hands each replica its"
                    " own logits"
                )
                assert data_parallel_splits is not None
                num_accepted, recovered, bonus = replica_verdict(
                    self.acceptance_sampler,
                    draft_tokens,
                    verified.replica_logits,
                    draft_probs_replicas,
                    devices=self.devices,
                    signal_buffers=signals,
                    data_parallel_splits=data_parallel_splits,
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    max_k=max_k,
                    top_p=top_p,
                    min_top_p=min_top_p,
                    in_thinking_phase=in_thinking_phase,
                    token_bitmasks=effective_bitmasks,
                    verify_lengths=verify_lengths,
                )
            else:
                assert verified.replica_logits is None, (
                    "a single replica's verify hands the driver the whole"
                    " batch's logits"
                )
                num_accepted, recovered, bonus = acceptance_verdict(
                    self.acceptance_sampler,
                    draft_tokens,
                    verified.logits,
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    max_k=max_k,
                    top_p=top_p,
                    min_top_p=min_top_p,
                    in_thinking_phase=in_thinking_phase,
                    token_bitmasks=effective_bitmasks,
                    draft_probs_full=draft_probs_full,
                    penalties=penalties,
                    verify_lengths=verify_lengths,
                )

            num_accepted, next_tokens = self._discard_absent_proposals(
                batch, num_accepted, recovered, bonus
            )

        with Graph.current.profile_scope(
            "draft_forward", color=ProfileScopeColor.ORANGE
        ):
            # A target with state the verify advanced lands it on the
            # accepted prefix before the draft runs.
            if verified.roll_forward is not None:
                verified.roll_forward(replace(batch, num_accepted=num_accepted))
            shifted_corrected = shift_corrected_tokens(
                self.merger,
                tokens,
                input_row_offsets,
                recovered,
                bonus,
                verify_lengths=verify_lengths,
                packed=packed,
                host_input_row_offsets=host_input_row_offsets,
                data_parallel_splits=anchor_splits,
            )

            all_draft_tokens, all_draft_dists, all_draft_scores = self._propose(
                batch,
                shifted_corrected,
                verified.hidden,
                num_accepted,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            if len(all_draft_tokens) > 1:
                new_token = ops.stack(all_draft_tokens, axis=-1)
            else:
                new_token = ops.unsqueeze(all_draft_tokens[0], -1)

        # The output order is the one spec_decode_outputs names: scores,
        # then verify_lengths, then the distributions. Sampled and draft tokens
        # leave the graph as int32, whatever dtype the sampler drew them in.
        outputs: list[TensorValue] = [
            num_accepted,
            next_tokens.cast(DType.int32),
            new_token.cast(DType.int32),
        ]
        if all_draft_scores is not None:
            outputs.append(ops.stack(all_draft_scores, axis=1))
        if verify_lengths is not None:
            assert no_proposals is not None
            # The engine reads the selection, which gives a no-proposal
            # row no slot, not the filler slots that row merged.
            verify_length_selection = ops.where(no_proposals, 0, verify_lengths)
            outputs.append(verify_length_selection)
        if all_draft_dists is not None:
            outputs.extend(
                ops.stack(steps, axis=1) for steps in all_draft_dists
            )
        return tuple(outputs)

    def _take_target_verdict(
        self,
        verdict: tuple[TensorValue, TensorValue, TensorValue],
        *,
        constrained: bool,
    ) -> tuple[TensorValue, TensorValue, TensorValue]:
        """Takes the target's own greedy verdict in place of the sampler's.

        Raises:
            ValueError: If the drafts are judged by any rule but greedy, or
                under a grammar, penalties or per-row verify lengths, which
                the verdict ignores.
        """
        if self.acceptance_sampler.acceptance_rule != "greedy" or constrained:
            raise ValueError(
                "the target judges all its drafts greedily, with no grammar,"
                " penalties or per-row verify lengths, so the graph needs"
                " greedy acceptance without any of them"
            )
        return verdict

    def _discard_absent_proposals(
        self,
        batch: SequentialBatch,
        num_accepted: TensorValue,
        recovered: TensorValue,
        bonus: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Zeroes the accepted count on rows that carried no real proposal.

        Two rows reach the sampler with nothing to verify: a prefill row, whose
        ``draft_tokens`` is ``[batch, 0]``, and a decode row padded entirely
        with :data:`MAGIC_DRAFT_TOKEN_ID` -- which is what a prefill row riding
        a mixed prefill+decode batch looks like. Reporting the sampler's number
        would inflate the acceptance metric and commit past the tokens the
        iteration actually produced, so the count is forced to zero and the
        committed token re-picked at that index.
        """
        # The bookkeeping runs where the drafts and the verdict live.
        device = batch.draft_tokens.device
        num_steps = batch.num_draft_tokens
        batch_size = batch.batch_size
        is_prefill = (
            _shape_to_scalar(num_steps, device, dtype=DType.uint32) == 0
        ).broadcast_to([batch_size])

        # The per-row branch computed the flag once; the plain path has
        # no selection to share it with, so it counts here.
        if batch.rows_without_proposals is not None:
            is_dummy_draft = batch.rows_without_proposals
        else:
            is_dummy_draft = rows_without_proposals(
                batch.draft_tokens, num_steps, device, padded=True
            )

        zero_accepted = ops.constant(
            0, num_accepted.dtype, device=device
        ).broadcast_to([batch_size])
        num_accepted = ops.where(
            is_prefill | is_dummy_draft, zero_accepted, num_accepted
        )
        return num_accepted, pick_next_tokens(recovered, bonus, num_accepted)

    def _propose(
        self,
        batch: SequentialBatch,
        shifted_corrected: TensorValue,
        target_hidden: _TargetHiddenT,
        num_accepted: TensorValue,
        *,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
    ) -> tuple[
        list[TensorValue],
        list[list[TensorValue]] | None,
        list[TensorValue] | None,
    ]:
        """Runs the draft ``num_draft_steps`` times, one token per step.

        Step 0 runs over the whole target-corrected sequence and gathers the
        hidden state at each request's accepted position; steps 1..K-1 run one
        token per request and carry that hidden state forward.

        Under ``draft_proposal="sampled"`` each step draws its token from the
        truncated draft distribution instead of taking its argmax, and reports
        the distribution it drew from so the acceptance test can run the
        ``min(1, p/q)`` ratio against the real ``q``.

        Under a per-row verify each pass's score is the top token's log-odds
        of that pass's raw draft logits, temperature 1, before any sampling
        transform.

        Args:
            batch: The merged iteration inputs every phase reads.
            shifted_corrected: Target-corrected tokens from the shift phase.
            target_hidden: Per-device hidden states the target produced.
            num_accepted: Accepted draft-token count per batch element.
            seed: Per-row RNG seed, keyed per step by ``_draft_step_seed``.
            temperature: Per-row temperature the draw is taken at.
            top_k: Per-row top-k cutoff the draw is truncated to.
            top_p: Per-row nucleus cutoff the draw is truncated to.

        Returns:
            One ``[batch_size]`` token tensor per draft step, in step order,
            the matching distributions under ``draft_proposal="sampled"``
            (``None`` otherwise), and the matching ``[batch_size]`` scores
            under a per-row verify (``None`` otherwise). The distributions
            hold one list of steps per device that keeps them: device 0's
            ``[batch_size, vocab_size]``, or each replica's ``[replica rows,
            vocab_size]`` on its first device when it draws per replica.
        """
        # The split record describes the verify rows, not the draft's.
        batch = without_mixed_step_split(
            replace(batch, num_accepted=num_accepted)
        )
        sampled = self._draft_proposal == "sampled"
        with Graph.current.profile_scope("draft_step_0"):
            proposer = self._proposer
            prefill: Proposed = _from_adapter(
                proposer,
                proposer.prefill(
                    _for_adapter(proposer, batch),
                    _for_adapter(proposer, shifted_corrected),
                    _for_adapter(proposer, target_hidden),
                ),
            )

            splits = (
                batch.distributed.data_parallel_splits
                if batch.distributed is not None
                else None
            )

            all_draft_dists: list[list[TensorValue]] | None = None
            all_draft_scores: list[TensorValue] | None = (
                [] if self._head_free_scores else None
            )
            replica_parameters: list[DraftRowParameters] = []

            # The hidden carry and the reused selection gather at the same
            # rows: broadcast the indices once, for whichever reads first.
            @functools.cache
            def accepted_idx() -> list[TensorValue]:
                return accepted_index_per_device(
                    merged_offsets=batch.merged_offsets,
                    num_accepted=num_accepted,
                    num_draft_tokens=batch.num_draft_tokens,
                    batch_size=batch.batch_size,
                    signal_buffers=batch.signal_buffers,
                    n_devs=len(self.devices),
                    device=batch.device0,
                    verify_lengths=batch.verify_lengths,
                    merged_live_ends=batch.merged_live_ends,
                )

            if self._replica_heads:
                assert prefill.replica_logits is not None, (
                    "under data parallelism a prefill hands each replica its"
                    " own logits"
                )
                assert splits is not None
                row_names = [
                    draft_probs_rows_name(replica)
                    for replica in range(self.data_parallel_degree)
                ]
                # Every step draws at the same per-row parameters, so they
                # are placed once, beside the accepted counts.
                accepted, *placed = replica_rows(
                    [
                        num_accepted,
                        *(
                            DraftRowParameters(seed, temperature, top_k, top_p)
                            if sampled
                            else ()
                        ),
                    ],
                    self.devices,
                    batch.signal_buffers,
                    splits,
                    "draft_step_0",
                    row_names,
                )
                replica_parameters = [
                    DraftRowParameters(*own)
                    for own in zip(*placed, strict=True)
                ]
                # Each replica gathers its accepted row before drawing, so
                # only its ``[rows, vocab]`` reach the kernel.
                next_draft_tokens, dists, scores = self._draw_per_replica(
                    batch,
                    [
                        ops.gather_nd(
                            _reshape_target_logits(
                                logits,
                                row_names[replica],
                                batch.num_draft_tokens,
                            ),
                            ops.unsqueeze(accepted[replica], axis=-1),
                            batch_dims=1,
                        )
                        for replica, logits in enumerate(prefill.replica_logits)
                    ],
                    row_names,
                    replica_parameters,
                    index=0,
                    scored=all_draft_scores is not None,
                )
                if dists is not None:
                    all_draft_dists = [[dist] for dist in dists]
                if scores is not None:
                    assert all_draft_scores is not None
                    all_draft_scores.append(
                        self._pad_skipped_rows(
                            batch, scores.rebind(["batch_size"]), fill=0
                        )
                    )
                carry_hidden = gather_accepted_hidden_states(
                    prefill.hidden,
                    merged_offsets=batch.merged_offsets,
                    merged_offsets_per_dev=batch.merged_offsets_per_dev,
                    num_accepted=num_accepted,
                    num_draft_tokens=batch.num_draft_tokens,
                    batch_size=batch.batch_size,
                    data_parallel_degree=self.data_parallel_degree,
                    data_parallel_splits=splits,
                    signal_buffers=batch.signal_buffers,
                    device=batch.device0,
                    split_prefix=self._proposer.split_prefix,
                    verify_lengths=batch.verify_lengths,
                    last_accepted_idx_per_dev=accepted_idx(),
                )
            elif prefill.token is not None:
                if sampled:
                    raise ValueError(
                        f"{type(self._proposer).__name__} gathers its own"
                        " step-0 token, so the driver never sees the"
                        " distribution it came from;"
                        " draft_proposal='sampled' needs a prefill that"
                        " returns logits over its window"
                    )
                if all_draft_scores is not None:
                    raise ValueError(
                        f"{type(self._proposer).__name__} gathers its own"
                        " step-0 token, so the driver never sees the logits"
                        " it came from; the per-row verify needs a"
                        " prefill that returns logits over its window"
                    )
                next_draft_tokens = prefill.token
                carry_hidden = prefill.carry
            else:
                assert prefill.logits is not None, (
                    "a prefill returns logits over its window, or a gathered"
                    " carry plus the token read off it"
                )
                draft_logits_3d = _reshape_target_logits(
                    prefill.logits,
                    batch.batch_size,
                    batch.num_draft_tokens,
                )
                gather_idx = ops.unsqueeze(num_accepted, axis=-1)
                if sampled:
                    assert self._vocab_size is not None
                    # Gather the accepted row before sampling, so only [batch,
                    # vocab] reaches the kernel rather than all batch * (K+1)
                    # rows. Token and distribution come out of one call, so
                    # they cannot disagree.
                    accepted_logits = ops.gather_nd(
                        draft_logits_3d, gather_idx, batch_dims=1
                    ).rebind([batch.batch_size, self._vocab_size])
                    next_draft_tokens, next_draft_dist = (
                        topk_fused_sampling_with_dist(
                            accepted_logits,
                            top_k=top_k,
                            temperature=temperature,
                            top_p=top_p,
                            seed=seed,
                        )
                    )
                    next_draft_tokens = next_draft_tokens.reshape([-1])
                    all_draft_dists = [
                        [
                            ops.rebind(
                                next_draft_dist,
                                [batch.batch_size, self._vocab_size],
                            )
                        ]
                    ]
                else:
                    draft_argmax = ops.squeeze(
                        ops.argmax(draft_logits_3d, axis=-1), axis=-1
                    )
                    next_draft_tokens = ops.gather_nd(
                        draft_argmax, gather_idx, batch_dims=1
                    ).reshape([-1])
                if all_draft_scores is not None:
                    # Step 0's score reads the accepted slot's own logits,
                    # raw and at temperature 1.
                    accepted_row = (
                        accepted_logits
                        if sampled
                        else ops.gather_nd(
                            draft_logits_3d, gather_idx, batch_dims=1
                        )
                    )
                    all_draft_scores.append(
                        self._pad_skipped_rows(
                            batch,
                            # The score keeps the pass's row dim, which is
                            # the batch's own here, so the stack lines up.
                            as_graph_values(top_token_logit(accepted_row))
                            .reshape([-1])
                            .rebind(["batch_size"]),
                            fill=0,
                        )
                    )
                carry_hidden = gather_accepted_hidden_states(
                    prefill.hidden,
                    merged_offsets=batch.merged_offsets,
                    merged_offsets_per_dev=batch.merged_offsets_per_dev,
                    num_accepted=num_accepted,
                    num_draft_tokens=batch.num_draft_tokens,
                    batch_size=batch.batch_size,
                    data_parallel_degree=self.data_parallel_degree,
                    data_parallel_splits=splits,
                    signal_buffers=batch.signal_buffers,
                    device=batch.device0,
                    split_prefix=self._proposer.split_prefix,
                    verify_lengths=batch.verify_lengths,
                    last_accepted_idx_per_dev=accepted_idx(),
                )

            # Gathered at the same accepted positions as the hidden carry.
            carry_reuse: list[TensorValue] = []
            if (reuse_spec := self._proposer.reuse) is not None:
                carry_reuse = gather_accepted_hidden_states(
                    prefill.reuse,
                    merged_offsets=batch.merged_offsets,
                    merged_offsets_per_dev=batch.merged_offsets_per_dev,
                    num_accepted=num_accepted,
                    num_draft_tokens=batch.num_draft_tokens,
                    batch_size=batch.batch_size,
                    data_parallel_degree=self.data_parallel_degree,
                    data_parallel_splits=splits,
                    signal_buffers=batch.signal_buffers,
                    device=batch.device0,
                    split_prefix=reuse_spec.split_prefix,
                    verify_lengths=batch.verify_lengths,
                    last_accepted_idx_per_dev=accepted_idx(),
                )

        # Counts kept on the host are summed there, at the cache lengths'
        # dtype, and the device gets only the finished lengths.
        offsets = batch.input_row_offsets
        count_dtype = DType.int64
        if num_accepted.device != batch.device0:
            offsets = (
                batch.distributed.host_input_row_offsets
                if batch.distributed is not None
                else offsets.to(num_accepted.device)
            )
            count_dtype = batch.draft_kv_collections[0].cache_lengths.dtype
        input_lengths = ops.rebind(
            (offsets[1:] - offsets[:-1]).cast(count_dtype),
            [batch.batch_size],
        )
        accepted_lengths = (
            input_lengths + num_accepted.cast(count_dtype)
        ).rebind([batch.batch_size])
        if accepted_lengths.device != batch.device0:
            accepted_lengths = accepted_lengths.to(batch.device0)

        if splits is not None:
            use_comm = len(self.devices) > 1
            cache_lengths_per_dev = increment_cache_lengths_from_counts(
                accepted_lengths,
                splits,
                [kv.cache_lengths for kv in batch.draft_kv_collections],
                batch.signal_buffers if use_comm else None,
            )
        else:
            # Without splits every device holds the whole batch, so there is no
            # local range to slice.
            accepted_per_dev = broadcast_per_device(
                accepted_lengths, batch.signal_buffers, len(self.devices)
            )
            cache_lengths_per_dev = [
                kv.cache_lengths
                + accepted.cast(kv.cache_lengths.dtype).rebind(
                    kv.cache_lengths.shape
                )
                for kv, accepted in zip(
                    batch.draft_kv_collections, accepted_per_dev, strict=True
                )
            ]

        draft_return_n_logits = ops.constant(
            1, DType.int64, DeviceRef.CPU()
        ).broadcast_to([1])

        # A skippable-draft graph takes the loop's offsets as an input. A
        # skipping step passes ``[0]``, zero sequences.
        decode_offsets = (
            batch.draft_block_offsets
            if batch.draft_block_offsets is not None
            else ops.range(
                start=0,
                stop=batch.input_row_offsets.shape[0],
                out_dim=batch.input_row_offsets.shape[0],
                device=batch.device0,
                dtype=DType.uint32,
            )
        )
        # Broadcast once so the draft can skip its own broadcast for every
        # step of the multi-step loop.
        decode_offsets_per_dev = broadcast_per_device(
            decode_offsets, batch.signal_buffers, len(self.devices)
        )
        # A skipping step drafts zero rows on every replica, so the replica
        # boundaries the loop splits by collapse with it. The draft KV still
        # holds each replica's full batch, so the cache-length advance above
        # keeps the batch's own splits.
        draft_splits = splits
        if not batch.drafts_all_rows and self.data_parallel_degree > 1:
            assert splits is not None
            draft_splits = _scale_splits_by_draft(splits, batch.num_draft_seqs)
        # The host mirror has to match ``decode_offsets``, which a skipping
        # step shrinks to ``[0]``. Each sequence in the loop has one query row,
        # so the mirror is just ``0..len(decode_offsets)``, built on the host
        # without reading the device.
        decode_distributed = (
            replace(
                batch.distributed,
                host_query_offsets=ops.range(
                    start=0,
                    stop=decode_offsets.shape[0],
                    out_dim=decode_offsets.shape[0],
                    device=DeviceRef.CPU(),
                    dtype=DType.uint32,
                ),
                data_parallel_splits=draft_splits,
            )
            if batch.distributed is not None and draft_splits is not None
            else None
        )

        decode_kv = self._apply_decode_swaps(batch.draft_kv_collections)
        unknown = set(self._proposer.passthrough_decode_swaps) - set(
            batch.passthrough_kv
        )
        if unknown:
            raise ValueError(
                f"passthrough_decode_swaps names {sorted(unknown)}, which "
                "the model did not pass in passthrough_kv "
                f"(got {sorted(batch.passthrough_kv)})"
            )
        decode_passthrough_kv = {
            name: (
                self._apply_decode_swaps(leaf)
                if name in self._proposer.passthrough_decode_swaps
                else leaf
            )
            for name, leaf in batch.passthrough_kv.items()
        }

        next_draft_tokens = next_draft_tokens.rebind([batch.batch_size])
        all_draft_tokens = [next_draft_tokens]

        # Step 0 is fused with the verify pass and writes the draft KV for the
        # tokens the target just accepted, so it always runs. Steps 1..N-1 only
        # deepen the proposal. Taking their seed rows through a gather whose
        # index extent is zero collapses the row count to zero, so every
        # remaining draft forward and lm_head runs on no rows. There is no
        # branch in the graph, and therefore none inside a device-graph
        # capture either.
        rows = batch.num_draft_seqs
        if not batch.drafts_all_rows:
            slot_ids = batch.draft_slot_ids
            assert slot_ids is not None
            # The drafter emits one row per sequence, so the count that
            # propagates through the loop is the offsets' sequence count, not
            # the selection's own extent. The two are equal at runtime but are
            # distinct symbols. Rebind onto the one the loop carries.
            next_draft_tokens = ops.gather(
                next_draft_tokens, slot_ids, axis=0
            ).rebind([rows])
            reuse_spec = self._proposer.reuse
            if self.data_parallel_degree > 1:
                # Each device carries only its replica's rows, and the step
                # either drafts all of them or none, so the selection is a
                # prefix of each replica's own count.
                assert draft_splits is not None
                tp_degree = len(self.devices) // self.data_parallel_degree
                carry_dims = [
                    self._carry_dim(1, i) for i in range(len(self.devices))
                ]
                carry_hidden = _replica_leading_rows(
                    carry_hidden, draft_splits, tp_degree, carry_dims
                )
                if reuse_spec is not None:
                    carry_reuse = _replica_leading_rows(
                        carry_reuse, draft_splits, tp_degree, carry_dims
                    )
                # Each replica's draw parameters shrink to the same prefix,
                # one field at a time across the replicas.
                draw_rows = _replica_draw_rows(batch, self.data_parallel_degree)
                replica_parameters = [
                    DraftRowParameters(*own)
                    for own in zip(
                        *(
                            _replica_leading_rows(
                                field, draft_splits, 1, draw_rows
                            )
                            for field in zip(*replica_parameters, strict=True)
                        ),
                        strict=True,
                    )
                ]
            else:
                # A sampled step draws each drafting row at that row's own
                # parameters, so they shrink with the rows.
                top_k, temperature, top_p, seed = (
                    ops.gather(param, slot_ids, axis=0).rebind([rows])
                    for param in (top_k, temperature, top_p, seed)
                )
                # The selection arrives on the first device, so it is
                # broadcast once and every device gathers from its own copy.
                slot_ids_per_dev = broadcast_per_device(
                    slot_ids, batch.signal_buffers, len(self.devices)
                )
                carry_hidden = gather_rows_per_device(
                    carry_hidden,
                    slot_ids_per_dev,
                    rows,
                    self._proposer.hidden_dim,
                )
                if reuse_spec is not None:
                    carry_reuse = gather_rows_per_device(
                        carry_reuse, slot_ids_per_dev, rows, reuse_spec.dim
                    )

        draft_input = DraftStepInput(
            tokens=next_draft_tokens, hidden=carry_hidden, reuse=carry_reuse
        )

        step_batch = replace(
            batch,
            return_n_logits=draft_return_n_logits,
            passthrough_kv=decode_passthrough_kv,
            query_offsets_per_dev=decode_offsets_per_dev,
            distributed=decode_distributed,
        )

        batch_context_lengths = batch.batch_context_lengths
        for index in range(1, self.num_draft_steps):
            with Graph.current.profile_scope(f"draft_step_{index}"):
                results = self._draft_pass(
                    batch,
                    step_batch,
                    draft_input,
                    index,
                    rows,
                    decode_kv,
                    cache_lengths_per_dev,
                    batch_context_lengths,
                    replica_parameters,
                    sampled=sampled,
                    all_draft_scores=all_draft_scores,
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                if results.step_dists is not None:
                    assert all_draft_dists is not None
                    for home, dist in zip(
                        all_draft_dists, results.step_dists, strict=True
                    ):
                        home.append(dist)
                if results.step_score is not None:
                    assert all_draft_scores is not None
                    all_draft_scores.append(results.step_score)
                all_draft_tokens.append(results.padded_tokens)
                draft_input = DraftStepInput(
                    tokens=results.next_draft_tokens,
                    hidden=results.carry_hidden,
                    reuse=draft_input.reuse,
                )
                cache_lengths_per_dev = results.cache_lengths
                batch_context_lengths = results.context_lengths
        return all_draft_tokens, all_draft_dists, all_draft_scores

    def _draft_pass(
        self,
        batch: SequentialBatch,
        step_batch: SequentialBatch,
        draft_input: DraftStepInput,
        index: int,
        rows: Dim,
        decode_kv: list[PagedCacheValues],
        cache_lengths_per_dev: list[TensorValue],
        batch_context_lengths: list[TensorValue],
        replica_parameters: Sequence[DraftRowParameters],
        *,
        sampled: bool,
        all_draft_scores: list[TensorValue] | None,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
    ) -> _DraftPass:
        """Runs one draft pass and returns its loop-carried values.

        A sampled draw reads one form of the sampling parameters. Under
        data parallelism it reads ``replica_parameters``, each replica's
        rows on its first device. Otherwise it reads ``seed``,
        ``temperature``, ``top_k`` and ``top_p``, the drafting rows' own.
        """
        draft_input = self._rebind_draft_input(draft_input, index, rows)
        step_kv: list[PagedCacheValues] = (
            [
                replace(kv, cache_lengths=cl)
                for kv, cl in zip(decode_kv, cache_lengths_per_dev, strict=True)
            ]
            if self._proposer.draft_cache is DraftCache.OWN
            else decode_kv
        )
        step_batch = replace(
            step_batch,
            draft_kv_collections=step_kv,
            draft_cache_lengths=cache_lengths_per_dev,
            batch_context_lengths=batch_context_lengths,
        )

        proposed: Proposed = _from_adapter(
            self._proposer,
            self._proposer.step(
                _for_adapter(self._proposer, step_batch),
                _for_adapter(self._proposer, draft_input),
                index,
            ),
        )

        step_dists: list[TensorValue] | None = None
        step_score: TensorValue | None = None
        if self._replica_heads:
            assert proposed.replica_logits is not None, (
                "under data parallelism a draft step hands each replica its"
                " own logits"
            )
            replica_rows_names = _replica_draw_rows(
                batch, self.data_parallel_degree
            )
            step_token_ids, dists, scores = self._draw_per_replica(
                batch,
                proposed.replica_logits,
                replica_rows_names,
                replica_parameters,
                index=index,
                scored=all_draft_scores is not None,
            )
            if dists is not None:
                step_dists = self._pad_skipped_replica_rows(
                    batch, dists, replica_rows_names
                )
            if scores is not None:
                step_score = self._pad_skipped_rows(
                    batch, scores.rebind([rows]), fill=0
                )
        elif proposed.token is not None and not sampled:
            step_token_ids = proposed.token.reshape([-1])
        elif sampled:
            assert proposed.logits is not None, (
                "a sampled draft step must return logits"
            )
            assert self._vocab_size is not None
            # A step's logits carry a different symbolic row identity
            # than the loop's row count. Rebind to line up with the
            # per-row sampling params.
            step_tokens, dist = topk_fused_sampling_with_dist(
                proposed.logits.rebind([rows, self._vocab_size]),
                top_k=top_k,
                temperature=temperature,
                top_p=top_p,
                seed=_draft_step_seed(seed, index),
            )
            step_token_ids = step_tokens.reshape([-1])
            # A skipped row proposes the invalid-draft sentinel, so it
            # carries no distribution: the verdict reads ``q == 0`` as
            # none and never divides by it.
            step_dists = [
                self._pad_skipped_rows(
                    batch,
                    ops.rebind(dist, [rows, self._vocab_size]),
                    fill=0,
                )
            ]
        else:
            assert proposed.logits is not None, (
                "a draft step must return logits or its token"
            )
            step_token_ids = ops.argmax(proposed.logits, axis=-1).reshape([-1])
        if all_draft_scores is not None and not self._replica_heads:
            assert proposed.logits is not None, (
                "a draft step that scores its drafts must return logits"
            )
            # A skipped row carries no score: a float output must
            # never see the int fill.
            step_score = self._pad_skipped_rows(
                batch,
                # The step's logits carry their own row identity;
                # rebind to the loop's rows so the stack lines up.
                as_graph_values(top_token_logit(proposed.logits))
                .reshape([-1])
                .rebind([rows]),
                fill=0,
            )

        # Name the row dim before the tokens are reused: the next step
        # embeds them and concatenates against the hidden carry, one
        # row per drafting request.
        next_draft_tokens = ops.rebind(step_token_ids, [rows])
        # Device graph capture records the output shapes and replays
        # into them, so the stacked output is fixed at
        # ``[batch_size, N]``. A skipping step pads its empty result
        # with the invalid-draft sentinel, which the next step's accept
        # already scores as zero. ``broadcast_to`` of a constant hoists
        # out of the loop, so the fill costs nothing per step.
        padded_tokens = self._pad_skipped_rows(batch, next_draft_tokens)
        carry_hidden = list(proposed.hidden)
        if self._proposer.draft_cache is DraftCache.OWN:
            cache_lengths_per_dev = [cl + 1 for cl in cache_lengths_per_dev]
        batch_context_lengths = [bcl + 1 for bcl in batch_context_lengths]
        return _DraftPass(
            padded_tokens=padded_tokens,
            next_draft_tokens=next_draft_tokens,
            step_dists=step_dists,
            step_score=step_score,
            carry_hidden=carry_hidden,
            cache_lengths=cache_lengths_per_dev,
            context_lengths=batch_context_lengths,
        )

    def _draw_per_replica(
        self,
        batch: SequentialBatch,
        logits: Sequence[TensorValue],
        rows: Sequence[DimLike],
        parameters: Sequence[DraftRowParameters],
        *,
        index: int,
        scored: bool,
    ) -> tuple[TensorValue, list[TensorValue] | None, TensorValue | None]:
        """Draws each replica's tokens from its own rows' logits.

        Each replica draws on its first device. ``logits`` holds each
        replica's ``[rows[r], vocab]`` logits, and ``parameters`` each
        replica's rows of the sampling parameters there, which a sampled
        draw keys for step ``index``. Every draw is keyed by its row's own
        seed, so a row draws the same token as in the whole batch.

        Returns:
            The tokens, joined on device 0, each replica's distributions
            under ``draft_proposal="sampled"``, and the tokens' head-free
            scores, joined on device 0, when ``scored``.
        """
        signals = batch.signal_buffers
        logits = [
            ops.rebind(value, [rows[replica], value.shape[-1]])
            for replica, value in enumerate(logits)
        ]
        dists: list[TensorValue] | None = None
        if self._draft_proposal == "sampled":
            assert self._vocab_size is not None
            drawn = [
                topk_fused_sampling_with_dist(
                    ops.rebind(value, [rows[replica], self._vocab_size]),
                    top_k=own.top_k,
                    temperature=own.temperature,
                    top_p=own.top_p,
                    seed=_draft_step_seed(own.seed, index),
                )
                for replica, (value, own) in enumerate(
                    zip(logits, parameters, strict=True)
                )
            ]
            tokens = [
                ops.rebind(token.reshape([-1]), [rows[replica]])
                for replica, (token, _) in enumerate(drawn)
            ]
            dists = [
                ops.rebind(dist, [rows[replica], self._vocab_size])
                for replica, (_, dist) in enumerate(drawn)
            ]
        else:
            tokens = [
                ops.rebind(
                    ops.argmax(value, axis=-1).reshape([-1]), [rows[replica]]
                )
                for replica, value in enumerate(logits)
            ]
        joined_tokens = join_replica_rows(tokens, self.devices, signals)
        scores = None
        if scored:
            scores = join_replica_rows(
                [
                    as_graph_values(top_token_logit(value)).reshape([-1])
                    for value in logits
                ],
                self.devices,
                signals,
            )
        return joined_tokens, dists, scores

    def _pad_skipped_replica_rows(
        self,
        batch: SequentialBatch,
        dists: list[TensorValue],
        rows: Sequence[DimLike],
    ) -> list[TensorValue]:
        """Restores each replica's own row count to a step's distributions.

        A skipped row carries no distribution: the verdict reads ``q == 0``
        as none and never divides by it.
        """
        if batch.drafts_all_rows:
            return dists
        padded = []
        for replica, dist in enumerate(dists):
            whole = Dim(draft_probs_rows_name(replica))
            skipped = ops.constant(
                0, dist.dtype, device=dist.device
            ).broadcast_to([whole - Dim(rows[replica]), dist.shape[-1]])
            padded.append(
                ops.concat([dist, skipped], axis=0).rebind(
                    [whole, dist.shape[-1]]
                )
            )
        return padded

    def _apply_decode_swaps(
        self, draft_kv_collections: list[PagedCacheValues]
    ) -> list[PagedCacheValues]:
        """Retarget the draft caches to a ``q = 1`` dispatch for the loop."""
        swaps = self._proposer.decode_swaps
        if self._proposer.draft_cache is DraftCache.PER_DEPTH:
            swaps = (*swaps, DecodeKVSwap.ZERO_CACHE_LENGTHS)
        if not swaps:
            return list(draft_kv_collections)

        one = ops.constant(1, DType.uint32, DeviceRef.CPU()).broadcast_to([1])

        def swapped(kv: PagedCacheValues) -> PagedCacheValues:
            change: dict[str, Any] = {}
            if DecodeKVSwap.MAX_PROMPT_LENGTH_ONE in swaps:
                change["max_prompt_length"] = one
            if DecodeKVSwap.DRAFT_ATTENTION_DISPATCH_METADATA in swaps:
                change["attention_dispatch_metadata"] = (
                    kv.draft_attention_dispatch_metadata
                )
            if DecodeKVSwap.DRAFT_MLA_NUM_PARTITIONS in swaps:
                change["mla_num_partitions"] = kv.draft_mla_num_partitions
            if DecodeKVSwap.ZERO_CACHE_LENGTHS in swaps:
                change["cache_lengths"] = ops.broadcast_to(
                    ops.constant(
                        0,
                        kv.cache_lengths.dtype,
                        kv.cache_lengths.device,
                    ),
                    kv.cache_lengths.shape,
                )
            return replace(kv, **change)

        return [swapped(kv) for kv in draft_kv_collections]

    def _pad_skipped_rows(
        self,
        batch: SequentialBatch,
        step_values: TensorValue,
        fill: int = MAGIC_DRAFT_TOKEN_ID,
    ) -> TensorValue:
        """Restores the ``batch_size`` leading dim of a step's result."""
        if batch.drafts_all_rows:
            return step_values
        trailing = list(step_values.shape[1:])
        batch_size = batch.batch_size
        skipped = ops.constant(
            fill, step_values.dtype, device=batch.device0
        ).broadcast_to([batch_size - batch.num_draft_seqs, *trailing])
        return ops.concat([step_values, skipped], axis=0).rebind(
            [batch_size, *trailing]
        )

    def _rebind_draft_input(
        self, draft_input: DraftStepInput, index: int, rows: Dim
    ) -> DraftStepInput:
        """Name each field's per-device batch dim for this step.

        Per-device shapes differ across DP replicas, so the dim name has to
        carry the device index; the draft rebinds it once inside ``__call__``.

        ``rows`` is the loop's row count, which is ``batch_size`` except on a
        skippable-draft graph, where it is the runtime count the offsets
        carry.
        """
        hidden_dim = self._proposer.hidden_dim
        reuse = self._proposer.reuse
        return DraftStepInput(
            tokens=draft_input.tokens,
            hidden=[
                draft_input.hidden[i].rebind(
                    [self._carry_dim(index, i, rows), hidden_dim]
                )
                for i in range(len(self.devices))
            ],
            # Shares the hidden carry's batch dim: one row per request, taken
            # at the same accepted position.
            reuse=[
                draft_input.reuse[i].rebind(
                    [self._carry_dim(index, i, rows), reuse.dim]
                )
                for i in range(len(self.devices))
            ]
            if reuse is not None
            else [],
        )

    def _carry_dim(
        self, index: int, device: int, rows: Dim | None = None
    ) -> Dim | str:
        """Name the carry's batch dim for one step on one device.

        A skippable-draft graph has no name for its runtime row count, so it
        carries the count itself. The per-step names exist to let a proposer
        assert equal shapes across steps, which a single symbolic count
        already does. Under DP each device holds only its replica's rows, so
        the per-device names stand. ``rows`` left unset means the usual
        ``batch_size``.
        """
        names = self._proposer.carry_dim_names
        if (
            rows is not None
            and rows != Dim("batch_size")
            and self.data_parallel_degree == 1
        ):
            return rows
        if not names.prefix:
            return "batch_size"
        if not names.per_device:
            return f"{names.prefix}{index}_batch"
        return f"{names.prefix}{index}_batch_dev_{device}"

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
