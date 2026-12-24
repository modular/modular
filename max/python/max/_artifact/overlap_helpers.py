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
"""Builds the overlap helper graphs.

The helpers feed each decode step's tokens on the device. An artifact stores
them as roles of its ``model`` component (:class:`HelperRole`), hashed like
every other graph.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Any, Protocol

from max import tree
from max.driver import Device
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops import scatter_nd_skip_oob_indices
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.tensor.compilation import CompiledCallable, LayoutTree, Signature
from max.tensor.sharding import TensorLayout
from max.tensor.sharding.types import as_layout

from .value_types import ArtifactError

# Token buffers and indices are int64 to match the engine's token dtype
# and the scheduler's slot-index type.
_TOK = DType.int64

# Sampled and draft tokens leave the graphs as int32, so the feeds take int32
# tokens and drafts and widen them into the int64 inputs they scatter into.
_DRAFT = DType.int32
_SAMPLED = DType.int32


def _build_realize_future_tokens_inplace(device_ref: DeviceRef) -> Graph:
    """Builds the graph that feeds the next decode batch's token input in place.

    It reads the previous batch's sampled tokens on the device (the
    async-overlap device-feedback primitive) and feeds every plain step, eager
    or captured. A captured forward is replayed against the buffer addresses it
    was captured with, and a replay has no way to rewire an input slot to a
    fresh tensor, so this scatters into the token buffer the engine already
    wired, leaving the address the capture baked untouched.

    ``dest_tokens`` is both the base and the destination. The host has already
    copied this step's placeholder tokens into it (correct for freshly-prefilled
    rows), and the scatter overwrites exactly the rows continuing from the
    previous step, so there is no separate ``curr_tokens`` input:

        dest_tokens[prev_to_curr_map[i]] = prev_generated_tokens[i]

    ``prev_to_curr_map[i]`` is the position in the current batch's flat token
    input where previous-batch row ``i``'s request starts (a token offset, which
    a widened row ahead of it moves past the row index), or an out-of-range
    sentinel when that request departed; those rows are skipped. Shapes are
    symbolic so one MEF serves every batch size.
    """
    dest_type = BufferType(_TOK, ["curr_batch"], device_ref)
    prev_tokens_type = TensorType(_SAMPLED, ["prev_batch"], device_ref)
    prev_to_curr_type = TensorType(_TOK, ["prev_batch"], device_ref)
    with Graph(
        "realize_future_tokens_inplace",
        input_types=[dest_type, prev_tokens_type, prev_to_curr_type],
    ) as graph:
        dest_tokens = graph.inputs[0].buffer
        prev_generated_tokens = graph.inputs[1].tensor
        prev_to_curr_map = graph.inputs[2].tensor
        realized = scatter_nd_skip_oob_indices(
            input=ops.buffer_load(dest_tokens),
            updates=prev_generated_tokens.cast(_TOK),
            indices=ops.unsqueeze(prev_to_curr_map, axis=-1),
        )
        ops.buffer_store(dest_tokens, realized)
        # No tensor outputs; `output()` packs the device chain, which is what
        # orders the store against the replay that reads the buffer.
        graph.output()
    return graph


def spec_realize_mixed_inplace_graph_name(
    dp: int,
    kv_groups: int,
    positions: bool = False,
    draft_scores: bool = False,
    broadcast: bool = False,
) -> str:
    """Returns the name of the speculative overlap feed for its geometry.

    The geometry is ``(dp, kv_groups)`` and whether the feed advances
    positions, scatters draft scores and broadcasts the cache-length bump
    over signal buffers.
    """
    suffix = "_positions" if positions else ""
    if draft_scores:
        suffix += "_scores"
    if broadcast:
        suffix += "_bcast"
    return f"spec_realize_mixed_inplace_dp{dp}_kv{kv_groups}{suffix}"


def _feed_drafts(
    dest_draft: BufferValue, prev_next_draft: TensorValue, indices: TensorValue
) -> None:
    """Scatters each previous row's leading drafts into its current row.

    A step proposes K drafts but may verify fewer
    (``--num-speculative-tokens-per-batch-size``), so the previous step's
    ``[prev_batch, prev_k]`` proposals are trimmed to the current
    ``[curr_batch, k]`` destination, ``k <= prev_k``, before the scatter.
    """
    curr_draft = ops.buffer_load(dest_draft)
    ops.buffer_store(
        dest_draft,
        scatter_nd_skip_oob_indices(
            input=curr_draft,
            updates=prev_next_draft[:, : curr_draft.shape[1]],
            indices=indices,
        ),
    )


def _advance_packed_positions(
    dest_positions: BufferValue,
    increments: TensorValue,
    window_starts: TensorValue,
    width: Dim,
) -> None:
    """Advances each fed row's window of 3-axis positions in a mixed step.

    A mixed step packs a prompt row's whole chunk beside the verify rows'
    ``k + 1`` windows, so the windows are not equal and a row index does not
    say where one starts. Each previous row's verify window starts where the
    caller says and spans ``width`` positions::

        dest_positions[:, starts[p] : starts[p] + width] += increments[p]

    A row with no current match starts at or past the end, so its whole
    window is out of range and skipped; a prompt row is never fed and keeps
    the positions the host staged.
    """
    current = ops.buffer_load(dest_positions)
    tokens = current.shape[1]
    device = window_starts.device
    steps = ops.range(0, width, 1, out_dim=width, dtype=_TOK, device=device)
    window_offsets = ops.unsqueeze(window_starts, -1) + ops.unsqueeze(steps, 0)
    window_increments = ops.broadcast_to(
        ops.unsqueeze(increments, -1), ["prev_batch", width]
    )
    zeros = ops.broadcast_to(
        ops.constant(0, dtype=_TOK, device=device), [tokens]
    )
    per_token = scatter_nd_skip_oob_indices(
        input=zeros,
        updates=window_increments.reshape([-1]),
        indices=window_offsets.reshape([-1, 1]),
    )
    ops.buffer_store(dest_positions, current + ops.unsqueeze(per_token, 0))


def _dim_on_device(dim: Dim, device: DeviceRef) -> TensorValue:
    """Returns ``dim`` as an int64 scalar on ``device``."""
    # A Dim-typed multiply lowers to a CPU constant, which mismatches the
    # device; the range trick keeps the scalar on-device.
    dim_cpu = ops.shape_to_tensor([dim])
    return ops.range(
        start=dim_cpu[0],
        stop=dim_cpu[0] + 1,
        out_dim=1,
        dtype=DType.int64,
        device=device,
    )[0]


def _feed_flat(
    dest: BufferValue,
    prev_scores: TensorValue,
    mapping: TensorValue,
    width: Dim,
) -> None:
    """Scatters each previous row's leading scores into its current row, flat.

    The destination is the same k-wide rows the drafts use, viewed flat;
    the flat indices keep the store's vector accesses aligned whatever k
    is. The source stays 2-D so a wider previous step trims to k.
    """
    cols = ops.range(
        start=0,
        stop=width,
        out_dim=width,
        device=mapping.device,
        dtype=DType.int64,
    )
    flat = ops.reshape(
        mapping[:, None] * _dim_on_device(width, mapping.device) + cols, [-1]
    )
    curr = ops.buffer_load(dest)
    ops.buffer_store(
        dest,
        scatter_nd_skip_oob_indices(
            input=curr,
            updates=ops.reshape(prev_scores[:, :width], [-1]),
            indices=ops.unsqueeze(flat, axis=-1),
        ),
    )


def _build_spec_realize_inplace_dp(
    device_refs: list[DeviceRef],
    data_parallel_degree: int,
    kv_groups: int,
    positions: bool = False,
    draft_scores: bool = False,
    signal_bytes: int = 0,
) -> Graph:
    """Graph: the speculative overlap feed, in place, in one dispatch.

    Under graph capture the fused spec forward is replayed against the
    buffer addresses it was captured with, and a replay cannot rewire an
    input slot to a fresh tensor. So the feed scatters into the captured
    input map's own buffers, which is the address the capture baked.

    A data-parallel export serves each attention replica's rows on that
    replica's devices, so the ``cache_lengths`` destinations hold one
    replica's rows. The increment is one global scatter on the first device,
    as the row map and the previous step's outputs are global, but each
    (group, device) destination is bumped with its own replica's
    rows-portion of it, sliced by the CPU replica bounds the engine wires per
    step. All groups of one device share the same rows, so each device gets
    the increment once: in one broadcast over the decoder's signal buffers
    when the build takes them (``signal_bytes``), else by one copy per
    device::

        dest_tokens[offsets[prev]] = prev_next_tokens[prev]
        dest_draft[curr]           = prev_next_draft[prev]
        dest_cache[g][d][r]       += increments[splits[r] .. splits[r + 1]]

    A step packs a prompt row's whole chunk into the token input, so a row
    index is not a token offset there: each previous row's bonus token
    lands at the token offset the engine passes for it, and the drafts and
    the cache bump stay row-indexed.

    At one replica the slice is the whole batch, so the build serves a
    tensor-parallel export with the same inputs as a data-parallel one, and
    at one KV group it serves an engine that keeps one cache-length buffer
    per device for all its caches.

    The previous tokens and drafts are the fused graph's int32 outputs. The
    destinations stay the engine's int64 inputs, so the sources are widened
    at the scatter.

    With ``positions`` the step also takes ``[3, merged_seq_len]`` position
    ids (M-RoPE) after the cache destinations, each row's window advanced by
    its increment. The positions hold each row's drafts after its tokens and
    the token offsets do not, so a row's window starts ``k`` positions later
    for each row ahead of it (:func:`_advance_packed_positions`).

    Input order: ``dest_tokens``, ``dest_draft``, ``dest_cache`` (group-major,
    device-minor), ``dest_positions`` when built with them, then
    ``prev_num_accepted``, ``prev_next_tokens``, ``prev_next_draft``,
    ``prev_to_curr_map``, the token offsets, the ``[dp + 1]`` replica row
    bounds on the host, and with ``signal_bytes`` one ``uint8`` signal
    buffer of that size per device, the decoder's own.

    ``draft_scores`` adds the per-row draft scores beside the drafts: one
    more float32 destination right after the drafts one, scattered from one
    more previous-step input right after the previous drafts, by the same
    row map and the same trim — the scores belong to the drafts the feed
    lands, so they take the drafts' path. The name gains the ``_scores``
    suffix.
    """
    n_devices = len(device_refs)
    if data_parallel_degree < 1 or n_devices % data_parallel_degree:
        raise ValueError(
            f"DP spec feedback needs a replica count dividing {n_devices}, "
            f"got {data_parallel_degree}"
        )
    if signal_bytes and n_devices < 2:
        raise ValueError(
            "a feed on one device has nothing to broadcast: build it without"
            " signal buffers"
        )
    per_replica = n_devices // data_parallel_degree
    dev0 = device_refs[0]
    dest_types: list[BufferType] = [
        # A mixed step packs prompt chunks, so its tokens outnumber its rows.
        BufferType(_TOK, ["curr_tokens"], dev0),
        BufferType(_TOK, ["curr_batch", "k"], dev0),
    ]
    if draft_scores:
        dest_types.append(
            BufferType(DType.float32, ["curr_batch_times_k"], dev0)
        )
    first_cache = len(dest_types)
    for _group in range(kv_groups):
        for i, dev in enumerate(device_refs):
            dest_types.append(
                BufferType(
                    DType.uint32, [f"replica_{i // per_replica}_batch"], dev
                )
            )
    if positions:
        dest_types.append(BufferType(_TOK, [3, "merged_seq_len"], dev0))
    prev_types = [
        TensorType(_TOK, ["prev_batch"], dev0),  # num_accepted
        TensorType(_SAMPLED, ["prev_batch"], dev0),  # next_tokens
        TensorType(_DRAFT, ["prev_batch", "prev_k"], dev0),  # drafts
    ]
    if draft_scores:
        prev_types.append(
            TensorType(DType.float32, ["prev_batch", "prev_k"], dev0)
        )
    prev_types.append(
        TensorType(_TOK, ["prev_batch"], dev0)
    )  # prev_to_curr_map
    prev_types.append(TensorType(_TOK, ["prev_batch"], dev0))  # token offsets
    # The replica row bounds, one per edge: host memory the engine wires per
    # step, as the fused graph's own `data_parallel_splits` input.
    prev_types.append(
        TensorType(_TOK, [data_parallel_degree + 1], DeviceRef.CPU())
    )
    n_inputs = len(dest_types) + len(prev_types)
    signal_types = (
        [BufferType(DType.uint8, [signal_bytes], dev) for dev in device_refs]
        if signal_bytes
        else []
    )
    name = spec_realize_mixed_inplace_graph_name(
        data_parallel_degree,
        kv_groups,
        positions,
        draft_scores,
        broadcast=bool(signal_bytes),
    )
    with Graph(
        name, input_types=[*dest_types, *prev_types, *signal_types]
    ) as graph:
        n_dest = len(dest_types)
        n_cache = kv_groups * n_devices
        prev = iter(graph.inputs[n_dest:])
        dest_tokens = graph.inputs[0].buffer
        dest_cache = [
            graph.inputs[first_cache + i].buffer for i in range(n_cache)
        ]
        prev_num_accepted = next(prev).tensor
        prev_next_tokens = next(prev).tensor
        prev_next_draft = next(prev).tensor
        prev_scores = next(prev).tensor if draft_scores else None
        prev_to_curr_map = next(prev).tensor
        offsets = next(prev).tensor
        splits = next(prev).tensor

        indices = ops.unsqueeze(prev_to_curr_map, axis=-1)
        # The drafts and the cache bump stay row-indexed; only the bonus token
        # goes where the batch's packed token input holds its row.
        ops.buffer_store(
            dest_tokens,
            scatter_nd_skip_oob_indices(
                input=ops.buffer_load(dest_tokens),
                updates=prev_next_tokens.cast(_TOK),
                indices=ops.unsqueeze(offsets, axis=-1),
            ),
        )
        dest_draft = graph.inputs[1].buffer
        _feed_drafts(dest_draft, prev_next_draft.cast(_TOK), indices)
        k = dest_draft.shape[1]
        if prev_scores is not None:
            _feed_flat(
                graph.inputs[2].buffer, prev_scores, prev_to_curr_map, Dim("k")
            )
        one = ops.broadcast_to(
            ops.constant(1, dtype=_TOK, device=dev0), ["prev_batch"]
        )
        zeros = ops.broadcast_to(
            ops.constant(0, dtype=_TOK, device=dev0), ["curr_batch"]
        )
        # One global increment per current row, scattered from the previous
        # step's accepted counts; each destination takes its replica's slice.
        increments = scatter_nd_skip_oob_indices(
            input=zeros, updates=prev_num_accepted + one, indices=indices
        )
        # Every device's groups take the same rows, so each device gets them
        # once: in one collective over the decoder's signal buffers, or by
        # one copy per device when the decoder takes none.
        shared = (
            ops.distributed_broadcast(
                increments,
                [value.buffer for value in graph.inputs[n_inputs:]],
            )
            if signal_bytes
            else [increments] * n_devices
        )
        for i, dev in enumerate(device_refs):
            replica = i // per_replica
            local = ops.slice_tensor(
                shared[i],
                [
                    (
                        slice(splits[replica], splits[replica + 1]),
                        f"replica_{replica}_batch",
                    )
                ],
            )
            if local.device != dev:
                local = ops.transfer_to(local, dev)
            for group in range(kv_groups):
                dest = dest_cache[group * n_devices + i]
                bumped = (ops.buffer_load(dest).cast(_TOK) + local).cast(
                    DType.uint32
                )
                ops.buffer_store(dest, bumped)
        if positions:
            # Each current row ahead of a fed row, a prompt row too, puts its
            # k drafts between the token offset and the row's window, which
            # starts at the row's one fed token. An unmatched row's start is
            # the merged length only while the engine's two skip sentinels are
            # the token count and the current row count.
            _advance_packed_positions(
                graph.inputs[first_cache + n_cache].buffer,
                prev_num_accepted + one,
                offsets + prev_to_curr_map * _dim_on_device(k, dev0),
                k + 1,
            )

        # No tensor outputs; `output()` packs the device chain, which is what
        # orders the stores against the replay that reads the buffers.
        graph.output()
    return graph


def _on_device_zero(
    build: Callable[[DeviceRef], Graph], device_refs: list[DeviceRef]
) -> Graph:
    return build(device_refs[0])


@dataclass(frozen=True)
class SpecFeed:
    """The geometry an overlap feed is built for."""

    tp: int
    """The devices the feed spans, every replica's."""
    kv_groups: int
    """The cache-length destinations per device."""
    dp: int = 1
    """The data-parallel replicas the feed slices each device's cache-length
    bump by."""
    positions: bool = False
    """Whether the feed also advances 3-axis positions."""
    draft_scores: bool = False
    """Whether the feed also scatters the previous step's draft scores."""
    drafts: bool = True
    """Whether the step feeds drafts: ``False`` for a sampled decoder's
    feed, which writes tokens alone (:func:`artifact_helper_builds`)."""
    signal_bytes: int = 0
    """The size of each of the decoder's signal buffers, one per device,
    which the feed then takes last and broadcasts the cache-length bump
    over; 0 when the feed broadcasts nothing (:func:`feed_signal_bytes`)."""

    def packed_build(self) -> Callable[[list[DeviceRef]], Graph]:
        """Returns the builder of the speculative feed.

        It takes the token offset each previous row's bonus token lands at.
        """
        return partial(
            _build_spec_realize_inplace_dp,
            data_parallel_degree=self.dp,
            kv_groups=self.kv_groups,
            positions=self.positions,
            draft_scores=self.draft_scores,
            signal_bytes=self.signal_bytes,
        )


def attention_cache_count(params: CacheLeafParamInterface) -> int:
    """Counts the attention caches in a KV parameter tree.

    These are the KV groups whose cache lengths a speculative step advances.
    Recurrent state has none.
    """
    if isinstance(params, MultiKVCacheParams):
        return sum(
            attention_cache_count(child) for child in params.children.values()
        )
    return 0 if isinstance(params, RecurrentStateParams) else 1


class SignedGraph(Protocol):
    """A compiled graph that reports every input, its signal buffers too."""

    def graph_signature(self) -> tuple[list[TensorLayout], tree.TreeDef]:
        """Returns the layouts and the structure of every graph input."""
        ...


def feed_signal_bytes(graph: SignedGraph, devices: int) -> int:
    """Returns the size of the signal buffers an overlap feed shares with a graph.

    The buffers are the graph's ``tp_signals`` group, one per device, which a
    serving engine allocates once and wires into every graph that takes it.
    A feed built with this size takes the same buffers and broadcasts over
    them, which needs two devices or more.

    Args:
        graph: The compiled graph the feed feeds.
        devices: The devices the graph spans.

    Returns:
        The size in bytes, or 0 when the graph takes no signal buffers or
        spans one device.

    Raises:
        ArtifactError: If the signal buffers are not one rank-1 ``uint8``
            buffer of one size per device.
    """
    if devices < 2:
        return 0
    layouts, in_tree = graph.graph_signature()
    pending = [tree.unflatten(in_tree, layouts)]
    while pending:
        node = pending.pop()
        if tree.kind_of(type(node)) == "tp_signals":
            buffers = node["signal"]
            kinds = {(buffer.dtype, len(buffer.shape)) for buffer in buffers}
            sizes = {int(buffer.shape[0]) for buffer in buffers}
            if (
                len(buffers) != devices
                or kinds != {(DType.uint8, 1)}
                or len(sizes) != 1
            ):
                raise ArtifactError(
                    f"the graph takes {len(buffers)} signal buffers over"
                    f" {devices} devices, not one rank-1 uint8 buffer of one"
                    " size per device"
                )
            return sizes.pop()
        if tree.is_node(node):
            pending.extend(tree.flatten_one_level(node)[0])
    return 0


@dataclass(frozen=True)
class HelperBuild:
    """One overlap helper an export ships, and how to build it."""

    name: str
    """The helper's role in an artifact."""
    n_devices: int
    """The devices the graph spans."""
    build: Callable[[list[DeviceRef]], Graph]
    """Returns the graph across the first ``n_devices`` devices."""


class HelperRole(str, Enum):
    """The role an artifact's overlap feed is stored under.

    An artifact's ``model`` component stores the feed beside the
    pipeline's own graphs.
    """

    OVERLAP_FEED = "overlap_feed"
    """The one overlap feed, in place, from the step in flight, each token
    at its row's token offset. A speculative graph's also writes each row's
    drafts, every (KV group, device) cache length and, for an M-RoPE graph,
    positions, sliced by replica (:func:`_build_spec_realize_inplace_dp`). A
    sampled decoder's writes tokens alone
    (:func:`_build_realize_future_tokens_inplace`): the host counts the
    tokens a sampled step has in flight."""


def artifact_helper_builds(
    feed: SpecFeed, per_row_verify: bool = False
) -> list[HelperBuild]:
    """Returns the overlap feed an artifact stores, named by its role.

    A speculative export ships the feed sliced by replica, so one input
    list serves every parallel layout and every step: a decode step's token
    offsets are its row indices. A sampled decoder's ships the token feed on
    its first device.

    Args:
        feed: The geometry of the export's feed; a sampled decoder's has
            ``drafts=False``.
        per_row_verify: Whether the pipeline verifies a per-row prefix, so
            its feed also scatters the previous step's draft scores.

    Returns:
        The feed's build.
    """
    if not feed.drafts:
        return [
            HelperBuild(
                HelperRole.OVERLAP_FEED.value,
                1,
                partial(_on_device_zero, _build_realize_future_tokens_inplace),
            )
        ]
    sliced = SpecFeed(
        tp=feed.tp,
        kv_groups=feed.kv_groups,
        dp=feed.dp,
        positions=feed.positions,
        draft_scores=per_row_verify,
        signal_bytes=feed.signal_bytes,
    )
    return [
        HelperBuild(
            HelperRole.OVERLAP_FEED.value,
            sliced.tp,
            sliced.packed_build(),
        )
    ]


def compile_helpers(
    devices: Sequence[Device], builds: Sequence[HelperBuild]
) -> dict[str, CompiledCallable[..., Any]]:
    """Compiles each helper for the first of ``devices`` it spans.

    Args:
        devices: The devices the export is compiled for.
        builds: The helpers, from :func:`artifact_helper_builds`.

    Returns:
        Each helper's graph keyed by its name, as a callable that describes
        the graph and exports its MEF.

    Raises:
        ArtifactError: If a helper spans more devices than the export.
    """
    compiled: dict[str, CompiledCallable[..., Any]] = {}
    for helper in builds:
        if helper.n_devices > len(devices):
            raise ArtifactError(
                f"overlap helper {helper.name} spans {helper.n_devices}"
                f" devices; the export has {len(devices)}"
            )
        span = list(devices[: helper.n_devices])
        graph = helper.build([DeviceRef.from_device(d) for d in span])
        in_layouts, in_tree = tree.flatten(
            (tuple(as_layout(value.type) for value in graph.inputs), {}),
            leaf=TensorLayout,
        )
        out_layouts, out_tree = tree.flatten(
            tree.map(as_layout, graph.output_tree), leaf=TensorLayout
        )
        signature = Signature(
            LayoutTree(tuple(in_layouts), in_tree),
            LayoutTree(tuple(out_layouts), out_tree),
        )
        compiled[helper.name] = CompiledCallable(
            signature, InferenceSession(devices=span).compile(graph), None
        )
    return compiled
