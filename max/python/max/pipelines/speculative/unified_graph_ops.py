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
"""Shared graph-building helpers for the unified speculative-decode modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from max.dtype import DType
from max.graph import (
    BufferValue,
    DeviceRef,
    Dim,
    DimLike,
    StaticDim,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops import (
    eagle_prefill_shift_tokens,
    inplace_memcpy,
    wait_host_value_with_dep,
)
from max.nn._graph_ops.sampling import (
    AcceptanceSampler,
    AcceptanceWatermark,
    LogitPenalties,
)
from max.nn._request_pools import PoolRows, RequestPool

from .draft_prefix import merge_draft_prefixes
from .ragged_token_merger import (
    RaggedTokenMerger,
    _shape_to_scalar,
    compute_host_merged_offsets,
)
from .spec_input_types import draft_probs_rows_name
from .verify_budget import rows_without_proposals, unverified_draft_placeholders

__all__ = [
    "TOPK_CANDIDATES_MAX",
    "DraftRowParameters",
    "accept_and_pick_next_tokens",
    "acceptance_verdict",
    "accepted_index_per_device",
    "apply_overlap_bitmask",
    "broadcast_per_device",
    "gather_accepted_hidden_states",
    "gather_rows_per_device",
    "join_replica_rows",
    "merge_tokens_and_host_offsets",
    "pick_next_tokens",
    "replica_rows",
    "replica_verdict",
    "shift_corrected_tokens",
    "topk_candidates",
]

# The stream a side-stream bitmask copy runs on. Its host wait holds every
# later launch on that stream until the grammar masks are published, so it
# must not share stream 1, where expert-parallel MoE runs its shared expert.
_BITMASK_STREAM_ID = 2

# Keep each chunk within the warp kernel's stable tie-order limit.
_TOPK_TIE_SPAN = 2048

# The largest k the GPU path of ``topk_candidates`` selects.
TOPK_CANDIDATES_MAX = 64


def _stage_width(length: int) -> int:
    """Prefers large divisors to keep the merge tree shallow."""
    for width in range(_TOPK_TIE_SPAN, _TOPK_TIE_SPAN // 2, -1):
        if length % width == 0:
            return width
    return 0


def _topk_stage(
    logits: TensorValue, k: int, width: int
) -> tuple[TensorValue, TensorValue]:
    """Keeps survivors in chunk order to preserve ties across chunks."""
    lead = list(logits.shape[:-1])
    chunks = int(logits.shape[-1]) // width
    vals, loc = ops.top_k(logits.reshape([*lead, chunks, width]), k, axis=-1)
    # Exhausted slots carry no score but can still index a merge gather.
    if not logits.device.is_cpu():
        loc = ops.max(loc, 0)
    off = ops.constant(
        [c * width for c in range(chunks)],
        DType.int64,
        device=logits.device,
    ).reshape([1] * len(lead) + [chunks, 1])
    flat: list[DimLike] = [*lead, chunks * k]
    return vals.reshape(flat), (loc + off).reshape(flat)


def _pad_to_span(value: TensorValue, fill_value: float) -> TensorValue:
    """Pads the last axis up to the tie span with ``fill_value``."""
    pad = (-int(value.shape[-1])) % _TOPK_TIE_SPAN
    if pad == 0:
        return value
    return ops.pad(value, [0] * (2 * value.rank - 1) + [pad], value=fill_value)


def _chunked_topk(
    logits: TensorValue, k: int
) -> tuple[TensorValue, TensorValue]:
    """Merges staged top-k so every stage stays within the tie span."""
    vocab = int(logits.shape[-1])
    if vocab <= _TOPK_TIE_SPAN:
        return ops.top_k(logits, k, axis=-1)
    lead = len(logits.shape) - 1
    width = _stage_width(vocab)
    if width == 0:
        logits = _pad_to_span(logits, float("-inf"))
        width = _TOPK_TIE_SPAN
    vals, ids = _topk_stage(logits, k, width)
    while int(ids.shape[-1]) > _TOPK_TIE_SPAN:
        length = int(ids.shape[-1])
        width = _stage_width(length)
        if width == 0:
            # Pad scores and indices together so merge gathers stay aligned.
            vals = _pad_to_span(vals, float("-inf"))
            ids = _pad_to_span(ids, length)
            width = _TOPK_TIE_SPAN
        vals, pos = _topk_stage(vals, k, width)
        ids = ops.gather_nd(ids, ops.unsqueeze(pos, -1), batch_dims=lead)
    vals, pos = ops.top_k(vals, k, axis=-1)
    if not vals.device.is_cpu():
        pos = ops.max(pos, 0)
    return vals, ops.gather_nd(ids, ops.unsqueeze(pos, -1), batch_dims=lead)


def topk_candidates(
    logits: TensorValue, k: int
) -> tuple[TensorValue, TensorValue]:
    """Selects distinct vocabulary ids by descending score and ascending id.

    Args:
        logits: Floating-point scores with a static last-axis vocabulary.
        k: Number of entries to select from each row.

    Returns:
        Scores and int64 ids in vocabulary range. NaNs rank and return as
        negative infinity, tied with negative infinities after finite scores.

    Raises:
        ValueError: If ``k`` falls outside the vocabulary bounds or exceeds
            ``TOPK_CANDIDATES_MAX`` on a GPU.
    """
    vocab = int(logits.shape[-1])
    if not 0 <= k <= vocab:
        raise ValueError(f"Expected k between 0 and {vocab}, got {k}")
    if k == 0:
        empty = logits[..., :0]
        return empty, empty.cast(DType.int64)

    dead = float("-inf")
    if logits.device.is_cpu():
        scores = ops.where(ops.is_nan(logits), dead, logits)
        if 2 * k > _TOPK_TIE_SPAN:
            return ops.top_k(scores, k, axis=-1)
        return _chunked_topk(scores, k)

    if k > TOPK_CANDIDATES_MAX:
        raise ValueError(
            f"GPU top-k supports at most {TOPK_CANDIDATES_MAX} ids, got {k}"
        )
    scores = ops.where(ops.is_nan(logits), dead, logits)
    values, ids = _chunked_topk(scores, k)

    # The first k ids contain enough unused tokens to fill every exhausted slot.
    slots = ops.range(0, k, dtype=DType.int64, device=logits.device)
    unused = ~(scores[..., :k] > dead)
    live_count = ops.sum((values > dead).cast(DType.int64))
    unused_before = ops.cumsum(unused.cast(DType.int64), exclusive=True)
    # Opposite ends keep discarded updates from overwriting selected ids.
    dest = unused_before + ops.where(unused, live_count, 2 * k - 1 - slots)
    filled = ops.scatter(
        ops.concat([ids, ids], axis=-1), slots.broadcast_to(ids.shape), dest
    )
    return values, filled[..., :k]


def broadcast_per_device(
    value: TensorValue,
    signal_buffers: Sequence[BufferValue],
    n_devs: int,
) -> list[TensorValue]:
    """One entry per device, broadcasting only when there is more than one.

    A ``distributed=False`` graph declares no signal buffers and so cannot
    broadcast at all; at one device the per-device list is the value itself.
    """
    if n_devs == 1:
        return [value]
    return ops.distributed_broadcast(value, list(signal_buffers))


def gather_rows_per_device(
    values: Sequence[TensorValue],
    row_ids_per_device: Sequence[TensorValue],
    rows: Dim,
    trailing_dim: DimLike,
) -> list[TensorValue]:
    """Gathers rows out of each device's copy of a ``[B, D]`` tensor.

    ``row_ids_per_device`` holds each device's own copy of the row indices,
    from :func:`broadcast_per_device`, so no gather reads its indices from
    another device. Each result is rebound to ``[rows, trailing_dim]``.
    """
    return [
        ops.gather(value, ids, axis=0).rebind([rows, trailing_dim])
        for value, ids in zip(values, row_ids_per_device, strict=True)
    ]


def gather_accepted_hidden_states(
    all_hs: Sequence[TensorValue],
    *,
    merged_offsets: TensorValue,
    merged_offsets_per_dev: Sequence[TensorValue],
    num_accepted: TensorValue,
    num_draft_tokens: Dim,
    batch_size: Dim,
    data_parallel_degree: int,
    data_parallel_splits: TensorValue | None,
    signal_buffers: Sequence[BufferValue],
    device: DeviceRef,
    split_prefix: str,
    verify_lengths: TensorValue | None = None,
    last_accepted_idx_per_dev: Sequence[TensorValue] | None = None,
    merged_live_ends: TensorValue | None = None,
) -> list[TensorValue]:
    """Gather each request's hidden state at its last accepted position.

    ``last_accepted_idx_per_dev``, from an earlier call's
    :func:`accepted_index_per_device`, spares a second broadcast of the same
    indices. When the merge's layout can park filler behind a row's live
    end, pass ``merged_live_ends``: the last live row then sits at the live
    end, not at the span end ``merged_offsets[j + 1]``.
    """
    n_devs = len(all_hs)
    if last_accepted_idx_per_dev is None:
        last_accepted_idx_per_dev = accepted_index_per_device(
            merged_offsets=merged_offsets,
            num_accepted=num_accepted,
            num_draft_tokens=num_draft_tokens,
            batch_size=batch_size,
            signal_buffers=signal_buffers,
            n_devs=n_devs,
            device=device,
            verify_lengths=verify_lengths,
            merged_live_ends=merged_live_ends,
        )

    return _gather_at_accepted(
        all_hs,
        last_accepted_idx_per_dev,
        merged_offsets_per_dev=merged_offsets_per_dev,
        data_parallel_degree=data_parallel_degree,
        data_parallel_splits=data_parallel_splits,
        split_prefix=split_prefix,
    )


def accepted_index_per_device(
    *,
    merged_offsets: TensorValue,
    num_accepted: TensorValue,
    num_draft_tokens: Dim,
    batch_size: Dim,
    signal_buffers: Sequence[BufferValue],
    n_devs: int,
    device: DeviceRef,
    verify_lengths: TensorValue | None = None,
    merged_live_ends: TensorValue | None = None,
) -> list[TensorValue]:
    """Each request's last accepted row in the merged window, per device.

    ``merged_live_ends``, when given, ends each row at its live end rather
    than at its span end, as :func:`gather_accepted_hidden_states` says.
    """
    if merged_live_ends is not None:
        last_idx = ops.cast(merged_live_ends, DType.int64) - 1
    else:
        last_idx = merged_offsets[1:] - 1
    if verify_lengths is not None:
        # A per-row step verifies k_r drafts, so the window's end backs off
        # by each row's own length, not the static draft count.
        last_accepted_idx = (
            ops.rebind(last_idx, [batch_size])
            - ops.cast(verify_lengths, DType.int64)
            + ops.cast(num_accepted, DType.int64)
        )
    elif num_accepted.device == device:
        idx_dtype = DType.int64
        num_draft_sentinel_gpu = _shape_to_scalar(num_draft_tokens, device)
        last_accepted_idx = (
            ops.rebind(last_idx, [batch_size])
            - num_draft_sentinel_gpu.broadcast_to([batch_size])
            + num_accepted
        ).cast(idx_dtype)
    else:
        # Counts kept on the host give the device a finished int32 index and
        # leave it no elementwise work.
        idx_dtype = DType.int32
        host = num_accepted.device
        num_draft_sentinel = _shape_to_scalar(
            num_draft_tokens, host, dtype=idx_dtype
        )
        last_accepted_idx = (
            ops.rebind(last_idx.to(host).cast(idx_dtype), [batch_size])
            - num_draft_sentinel.broadcast_to([batch_size])
            + num_accepted.cast(idx_dtype)
        ).to(device)
    # Broadcast once; the caller slices by DP splits (DP mode, each device
    # holds its local batch shard) or gathers directly (TP mode, each device
    # holds a full replica).
    return broadcast_per_device(last_accepted_idx, signal_buffers, n_devs)


def _gather_at_accepted(
    all_hs: Sequence[TensorValue],
    last_accepted_idx_per_dev: Sequence[TensorValue],
    *,
    merged_offsets_per_dev: Sequence[TensorValue],
    data_parallel_degree: int,
    data_parallel_splits: TensorValue | None,
    split_prefix: str,
) -> list[TensorValue]:
    n_devs = len(all_hs)
    idx_dtype = last_accepted_idx_per_dev[0].dtype
    draft_hs: list[TensorValue] = []
    if data_parallel_degree > 1:
        assert data_parallel_splits is not None
        tp_degree = n_devs // data_parallel_degree
        for i in range(n_devs):
            replica = i // tp_degree
            start = data_parallel_splits[replica]
            end = data_parallel_splits[replica + 1]
            global_idx_dev_i = ops.slice_tensor(
                last_accepted_idx_per_dev[i],
                [(slice(start, end), f"{split_prefix}_batch_split_{i}")],
            )
            local_seq_offset_i = merged_offsets_per_dev[i][start].cast(
                idx_dtype
            )
            local_idx_dev_i = global_idx_dev_i - local_seq_offset_i
            draft_hs.append(ops.gather(all_hs[i], local_idx_dev_i, axis=0))
    else:
        # TP / single-device: each all_hs[i] is a full replica, index
        # directly with the global accepted-idx on each device.
        for i in range(n_devs):
            draft_hs.append(
                ops.gather(all_hs[i], last_accepted_idx_per_dev[i], axis=0)
            )
    return draft_hs


def apply_overlap_bitmask(
    pinned_bitmask: TensorValue | None,
    wait_payload: TensorValue | None,
    device_bitmask_scratch: BufferValue | None,
    *,
    num_steps: Dim,
    device: DeviceRef,
    side_stream: bool = False,
) -> TensorValue | None:
    """Gate the model stream on the constrained-decoding bitmask H2D.

    With ``side_stream``, the wait and the copy run on their own stream, which
    the model stream waits for only where it reads the returned bitmask. Issued
    ahead of the forward, the copy then overlaps it.
    """
    if not (
        (pinned_bitmask is None)
        == (wait_payload is None)
        == (device_bitmask_scratch is None)
    ):
        raise ValueError(
            "pinned_bitmask, wait_payload, and device_bitmask_scratch "
            "must be either all None or all non-None; got "
            f"pinned_bitmask={'set' if pinned_bitmask is not None else 'None'}, "
            f"wait_payload={'set' if wait_payload is not None else 'None'}, "
            f"device_bitmask_scratch={'set' if device_bitmask_scratch is not None else 'None'}"
        )
    if (
        pinned_bitmask is None
        or wait_payload is None
        or device_bitmask_scratch is None
    ):
        return None
    pinned, payload, scratch = (
        pinned_bitmask,
        wait_payload,
        device_bitmask_scratch,
    )

    def copy() -> TensorValue:
        wait_host_value_with_dep(payload, scratch, device=device)
        inplace_memcpy(scratch, pinned)
        # Trim the persistent buffer's worst-case num_speculative_tokens + 1
        # rows down to num_steps + 1 so the acceptance sampler's rebind to
        # num_steps + 1 lines up. Position i holds the FSM state with i
        # drafts consumed, so positions 0..num_steps cover the num_steps
        # draft-verification slots plus the bonus slot at index num_steps; the
        # target never emits logits for the trailing worst-case rows this
        # iteration.
        return scratch[:, : num_steps + 1, :]

    if not side_stream:
        return copy()
    # The region's result type is declared up front, so pin the slice to it.
    shape = [scratch.shape[0], num_steps + 1, scratch.shape[2]]
    (bitmask,) = ops.side_stream(
        [],
        lambda: [copy().rebind(shape)],
        result_types=[TensorType(scratch.dtype, shape, device=device)],
        stream_id=_BITMASK_STREAM_ID,
    )
    return bitmask


def _offsets_beside(
    tokens: TensorValue,
    input_row_offsets: TensorValue,
    host_input_row_offsets: TensorValue | None = None,
) -> TensorValue:
    """Returns the row offsets on the tokens' device."""
    if input_row_offsets.device == tokens.device:
        return input_row_offsets
    if (
        host_input_row_offsets is not None
        and host_input_row_offsets.device == tokens.device
    ):
        return host_input_row_offsets
    return input_row_offsets.to(tokens.device)


def _rebind_if_dynamic(x: TensorValue, name: str) -> TensorValue:
    """Names the leading dim of ``x`` unless it is already static.

    A pinned trace keeps its static extent, so its graph names no merged
    length.
    """
    if isinstance(x.shape[0], StaticDim):
        return x
    return ops.rebind(x, [name])


def merge_tokens_and_host_offsets(
    merger: RaggedTokenMerger,
    tokens: TensorValue,
    input_row_offsets: TensorValue,
    draft_tokens: TensorValue,
    host_input_row_offsets: TensorValue | None,
) -> tuple[TensorValue, TensorValue, TensorValue | None]:
    """Merge prompt + draft tokens and compute the CPU-side merged offsets.

    The host mirror is ``None`` for a single-device graph, whose signature
    declares no host offsets to mirror.
    """
    merged_tokens, merged_offsets = merger(
        tokens,
        _offsets_beside(tokens, input_row_offsets, host_input_row_offsets),
        draft_tokens,
    )
    # The KV cache and the broadcast read the merged offsets on the device.
    merged_offsets = merged_offsets.to(input_row_offsets.device)
    merged_tokens = _rebind_if_dynamic(merged_tokens, "merged_seq_len")
    merged_offsets = ops.rebind(merged_offsets, [input_row_offsets.shape[0]])
    host_merged_offsets = (
        compute_host_merged_offsets(
            host_input_row_offsets, draft_tokens.shape[1]
        )
        if host_input_row_offsets is not None
        else None
    )
    return merged_tokens, merged_offsets, host_merged_offsets


def acceptance_verdict(
    acceptance_sampler: AcceptanceSampler,
    draft_tokens: TensorValue,
    logits: TensorValue,
    *,
    seed: TensorValue,
    temperature: TensorValue,
    top_k: TensorValue,
    max_k: TensorValue,
    top_p: TensorValue,
    min_top_p: TensorValue,
    in_thinking_phase: TensorValue | None = None,
    token_bitmasks: TensorValue | None = None,
    draft_probs_full: TensorValue | RequestPool | None = None,
    penalties: LogitPenalties | None = None,
    verify_lengths: TensorValue | None = None,
    rows: DimLike = "batch_size",
    watermark: AcceptanceWatermark | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Judges the drafts of the rows of ``logits``.

    Under a per-row verify the sampled verdict judges with
    ``verify_lengths``. The argmax verdicts reject a masked draft id
    instead, so they take each row's drafts past its length as
    placeholders; a synthetic rate refuses the pair.

    A row without proposals, such as a prompt row in a verify step, reads none
    from the engine's pool. Its pool row still holds the proposals of the
    request's last drafting step.

    Returns:
        ``(first_rejected_idx, recovered_tokens, bonus_tokens)``, as
        :class:`AcceptanceSampler` returns them.
    """
    if (
        verify_lengths is not None
        and acceptance_sampler.draft_proposal != "sampled"
    ):
        draft_tokens = unverified_draft_placeholders(
            draft_tokens, verify_lengths
        )
        verify_lengths = None
    proposal: TensorValue | PoolRows | None
    if isinstance(draft_probs_full, RequestPool):
        proposal = draft_probs_full.entries(draft_tokens.shape[1])
        no_proposals = rows_without_proposals(
            draft_tokens,
            draft_tokens.shape[1],
            draft_tokens.device,
            padded=True,
        )
        proposal = PoolRows(
            proposal.pool,
            ops.where(ops.unsqueeze(no_proposals, 1), -1, proposal.rows),
        )
    else:
        proposal = draft_probs_full
    return acceptance_sampler(
        draft_tokens,
        logits,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        max_k=max_k,
        top_p=top_p,
        min_top_p=min_top_p,
        in_thinking_phase=in_thinking_phase,
        token_bitmasks=token_bitmasks,
        draft_probs_full=proposal,
        penalties=penalties,
        rows=rows,
        verify_lengths=verify_lengths,
        watermark=watermark,
    )


def pick_next_tokens(
    recovered: TensorValue, bonus: TensorValue, index: TensorValue
) -> TensorValue:
    """Returns the token each row commits at ``index`` of its verdict.

    That is the target's token at the first rejected draft, or the bonus
    when ``index`` is past every draft.
    """
    return ops.gather_nd(
        ops.concat([recovered, bonus], axis=1),
        ops.unsqueeze(index, axis=-1),
        batch_dims=1,
    )


def accept_and_pick_next_tokens(
    acceptance_sampler: AcceptanceSampler,
    draft_tokens: TensorValue,
    logits: TensorValue,
    *,
    seed: TensorValue,
    temperature: TensorValue,
    top_k: TensorValue,
    max_k: TensorValue,
    top_p: TensorValue,
    min_top_p: TensorValue,
    in_thinking_phase: TensorValue | None = None,
    token_bitmasks: TensorValue | None = None,
    draft_probs_full: TensorValue | None = None,
    penalties: LogitPenalties | None = None,
    verify_lengths: TensorValue | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """Judges the drafts, then picks each row's next token at its verdict."""
    num_accepted, recovered, bonus = acceptance_verdict(
        acceptance_sampler,
        draft_tokens,
        logits,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        max_k=max_k,
        top_p=top_p,
        min_top_p=min_top_p,
        in_thinking_phase=in_thinking_phase,
        token_bitmasks=token_bitmasks,
        draft_probs_full=draft_probs_full,
        penalties=penalties,
        verify_lengths=verify_lengths,
    )
    return (
        num_accepted,
        recovered,
        bonus,
        pick_next_tokens(recovered, bonus, num_accepted),
    )


class DraftRowParameters(NamedTuple):
    """A sampled draft's per-row sampling parameters, each ``[rows]``."""

    seed: TensorValue
    temperature: TensorValue
    top_k: TensorValue
    top_p: TensorValue


def replica_rows(
    values: Sequence[TensorValue],
    devices: Sequence[DeviceRef],
    signal_buffers: Sequence[BufferValue],
    data_parallel_splits: TensorValue,
    name: str,
    rows: Sequence[DimLike] | None = None,
) -> list[list[TensorValue]]:
    """Places each replica's rows of ``values`` on the replica's first device.

    Each broadcast is a barrier, and a device can reach it before or after
    its other work, so the values share as few broadcasts as their dtypes
    allow: one per carrier dtype and shape.

    Args:
        values: ``[batch, ...]`` tensors on device 0.
        devices: Every device, each replica's in turn.
        signal_buffers: The devices' signal buffers.
        data_parallel_splits: ``[replicas + 1]`` row offsets of the replicas.
        name: Names each replica's slice ``{name}_{replica}``. Dims that
            share a name share an extent, so each call site names its own.
        rows: Each replica's row dim, :func:`draft_probs_rows_name` by
            default.

    Returns:
        One list per value, of its ``[replica rows, ...]`` tensor per
        replica.
    """
    n_replicas = int(data_parallel_splits.shape[0]) - 1
    per_replica = len(devices) // n_replicas
    splits = data_parallel_splits
    if rows is None:
        rows = [draft_probs_rows_name(replica) for replica in range(n_replicas)]
    groups: list[tuple[DType, list[Dim], list[int]]] = []
    for index, value in enumerate(values):
        # Integers and booleans share an int64 carrier: the cast widens
        # exactly, wraps same-width casts in two's complement and maps a
        # boolean to 0 or 1 and back, so a uint64 seed round-trips. The graph
        # has no bitcast, so each float dtype travels apart.
        integral = value.dtype.is_integral() or value.dtype == DType.bool
        carrier = DType.int64 if integral else value.dtype
        shape = list(value.shape)
        for group_carrier, group_shape, members in groups:
            if group_carrier == carrier and group_shape == shape:
                members.append(index)
                break
        else:
            groups.append((carrier, shape, [index]))
    placed: list[list[TensorValue]] = [[] for _ in values]
    for carrier, _, members in groups:
        if len({values[index].dtype for index in members}) == 1:
            # A group of one dtype travels uncast.
            carrier = values[members[0]].dtype
        whole = broadcast_per_device(
            ops.stack([values[index].cast(carrier) for index in members]),
            signal_buffers,
            len(devices),
        )
        for slot, index in enumerate(members):
            value = values[index]
            placed[index] = [
                ops.slice_tensor(
                    whole[replica * per_replica],
                    [
                        slot,
                        (
                            slice(splits[replica], splits[replica + 1]),
                            f"{name}_{replica}",
                        ),
                        ...,
                    ],
                )
                .cast(value.dtype)
                .rebind([rows[replica], *value.shape[1:]])
                for replica in range(n_replicas)
            ]
    return placed


def join_replica_rows(
    values: Sequence[TensorValue],
    devices: Sequence[DeviceRef],
    signal_buffers: Sequence[BufferValue],
) -> TensorValue:
    """Joins each replica's rows, on its first device, onto device 0.

    The replicas' rows follow one another in replica order, which is the
    batch's own. A replica's other devices contribute no rows, so the one
    gather joins each replica's once.
    """
    per_replica = len(devices) // len(values)
    joined = [
        values[device // per_replica]
        if device % per_replica == 0
        else ops.broadcast_to(
            ops.constant(0, values[0].dtype, device=devices[device]),
            [0, *values[0].shape[1:]],
        )
        for device in range(len(devices))
    ]
    return ops.allgather(joined, list(signal_buffers))[0]


def replica_verdict(
    acceptance_sampler: AcceptanceSampler,
    draft_tokens: TensorValue,
    replica_logits: Sequence[TensorValue],
    draft_probs: Sequence[TensorValue | RequestPool] | None,
    *,
    devices: Sequence[DeviceRef],
    signal_buffers: Sequence[BufferValue],
    data_parallel_splits: TensorValue,
    seed: TensorValue,
    temperature: TensorValue,
    top_k: TensorValue,
    max_k: TensorValue,
    top_p: TensorValue,
    min_top_p: TensorValue,
    in_thinking_phase: TensorValue | None = None,
    token_bitmasks: TensorValue | None = None,
    verify_lengths: TensorValue | None = None,
    watermarks: Sequence[AcceptanceWatermark] | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Judges each data-parallel replica's drafts on its first device.

    ``replica_logits`` holds each replica's rows of the verify logits on its
    first device, and ``draft_probs`` a sampled draft's distributions there,
    which never leave that device. Every draw is keyed by its row's own seed
    and position in the request, never by the row's slot, so a row gets the
    verdict it would have in the whole batch. The per-row inputs reach the
    replicas in one :func:`replica_rows` call, and only the small verdicts
    return to device 0, in one gather.

    Args:
        acceptance_sampler: The sampler that judges each replica's rows.
        draft_tokens: ``[batch, K]`` drafts, on device 0.
        replica_logits: Each replica's verify logits, on its first device.
        draft_probs: Each replica's draft distributions, on its first
            device, under ``draft_proposal="sampled"``.
        devices: Every device, each replica's in turn.
        signal_buffers: The devices' signal buffers.
        data_parallel_splits: ``[replicas + 1]`` row offsets of the replicas.
        seed: Per-row RNG seed.
        temperature: Per-row temperature.
        top_k: Per-row top-k cutoff.
        max_k: Largest ``top_k`` in the batch.
        top_p: Per-row nucleus cutoff.
        min_top_p: Smallest ``top_p`` in the batch.
        in_thinking_phase: Per-row reasoning-span flags.
        token_bitmasks: Packed grammar masks.
        watermarks: Optional text watermarks, one per replica.
        verify_lengths: Each row's verified draft count under a per-row
            verify, which :func:`acceptance_verdict` judges with.

    Returns:
        ``(first_rejected_idx, recovered_tokens, bonus_tokens)`` for the
        whole batch on device 0, as :class:`AcceptanceSampler` returns them.
    """
    n_replicas = len(replica_logits)
    n = draft_tokens.shape[1]
    per_row = {
        "tokens": draft_tokens,
        "seed": seed,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "bitmask": token_bitmasks,
        "thinking": in_thinking_phase,
        "lengths": verify_lengths,
    }
    given = {key: value for key, value in per_row.items() if value is not None}
    placed = dict(
        zip(
            given,
            replica_rows(
                list(given.values()),
                devices,
                signal_buffers,
                data_parallel_splits,
                "replica_verdict",
            ),
            strict=True,
        )
    )
    verdicts = []
    dtypes: tuple[DType, DType, DType] | None = None
    for replica in range(n_replicas):
        own = {key: rows[replica] for key, rows in placed.items()}
        first_rejected, recovered, bonus = acceptance_verdict(
            acceptance_sampler,
            own["tokens"],
            replica_logits[replica],
            seed=own["seed"],
            temperature=own["temperature"],
            top_k=own["top_k"],
            max_k=max_k,
            top_p=own["top_p"],
            min_top_p=min_top_p,
            in_thinking_phase=own.get("thinking"),
            token_bitmasks=own.get("bitmask"),
            draft_probs_full=(
                draft_probs[replica] if draft_probs is not None else None
            ),
            rows=draft_probs_rows_name(replica),
            verify_lengths=own.get("lengths"),
            watermark=watermarks[replica] if watermarks is not None else None,
        )
        dtypes = (first_rejected.dtype, recovered.dtype, bonus.dtype)
        # One int64 matrix per replica: ``[first_rejected | recovered |
        # bonus]``, so a single gather carries all three.
        verdicts.append(
            ops.concat(
                [
                    ops.unsqueeze(first_rejected.cast(DType.int64), axis=1),
                    recovered.cast(DType.int64),
                    bonus.cast(DType.int64),
                ],
                axis=1,
            )
        )
    gathered = join_replica_rows(verdicts, devices, signal_buffers).rebind(
        ["batch_size", n + 2]
    )
    assert dtypes is not None
    return (
        ops.squeeze(gathered[:, 0:1], axis=1).cast(dtypes[0]),
        gathered[:, 1:-1].cast(dtypes[1]),
        gathered[:, -1:].cast(dtypes[2]),
    )


def shift_corrected_tokens(
    merger: RaggedTokenMerger,
    tokens: TensorValue,
    input_row_offsets: TensorValue,
    recovered: TensorValue,
    bonus: TensorValue,
    verify_lengths: TensorValue | None = None,
    packed: Dim | None = None,
    host_input_row_offsets: TensorValue | None = None,
    data_parallel_splits: TensorValue | None = None,
) -> TensorValue:
    """Re-merge with target-corrected tokens and shift for the draft input.

    With ``verify_lengths`` set, each row's corrected sequence is the prompt
    plus its first ``k_r`` recovered tokens, and the token appended at its
    end is the target's token at slot ``k_r``. With
    ``data_parallel_splits`` the merge anchors each replica at its mirror
    slot, as :func:`merge_draft_prefixes` does, and the appended token
    sits at the row's live end, ahead of any filler.
    """
    if verify_lengths is None or packed is None:
        corrected_merged, corrected_offsets = merger(
            tokens,
            _offsets_beside(tokens, input_row_offsets, host_input_row_offsets),
            recovered,
        )
        corrected_merged = _rebind_if_dynamic(
            corrected_merged, "merged_seq_len"
        )
        corrected_offsets = ops.rebind(
            corrected_offsets, [input_row_offsets.shape[0]]
        )
        return eagle_prefill_shift_tokens(
            corrected_merged, corrected_offsets, bonus.reshape((-1,))
        )
    corrected_merged, corrected_offsets, live_ends = merge_draft_prefixes(
        tokens,
        input_row_offsets,
        recovered,
        verify_lengths,
        packed,
        data_parallel_splits,
    )
    # Slot k_r of [recovered | bonus] is the target's token the row
    # commits at its first unverified position.
    shift_next_tokens = pick_next_tokens(
        recovered, bonus, verify_lengths
    ).reshape((-1,))
    corrected_merged = ops.rebind(corrected_merged, ["merged_seq_len"])
    corrected_offsets = ops.rebind(corrected_offsets, ["input_row_offsets_len"])
    shifted = eagle_prefill_shift_tokens(
        corrected_merged, corrected_offsets, shift_next_tokens
    )
    if data_parallel_splits is None:
        return shifted
    # The kernel appends at the span end; an anchored row's filler sits
    # behind its live end, so the token moves to the last live slot.
    return ops.scatter_nd(
        shifted,
        shift_next_tokens,
        ops.unsqueeze(live_ends.cast(DType.int64) - 1, axis=-1),
    )
