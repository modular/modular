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
"""Merges prompt tokens with each row's chosen prefix of draft tokens."""

__all__ = [
    "check_replica_frame",
    "check_replicated",
    "check_row_partition",
    "merge_draft_prefixes",
    "merged_live_ends",
    "merged_offsets_on_mesh",
    "place_on_mesh",
    "plain_verify_rows",
    "prefix_row_indices",
    "replica_axis",
    "replica_frame_mapping",
    "verify_rows",
]

from collections.abc import Sequence

from max import functional as F
from max.dtype import DType
from max.graph import Dim, DimLike, TensorValue, ops
from max.nn._graph_ops import merge_ragged_tensors
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Replicated,
    Sharded,
    Unknown,
)
from max.tensor.sharding.action import PerShard

from .gated_delta_rollback import _row_plan
from .ragged_token_merger import _shape_to_scalar
from .verify_budget import replica_row_bounds


def merged_live_ends(
    merged_offsets: TensorValue,
    prompt_offsets: TensorValue,
    verify_lengths: TensorValue,
    batch_dim: DimLike = "batch_size",
) -> TensorValue:
    """Returns each row's live end in the merged frame.

    A row's live rows are its prompt rows plus its live drafts, so its
    live end is its merged start plus both counts. An anchored merge can
    pad a row with filler behind that end, so a consumer that wants a
    row's last live row must read this tensor, not the span end
    ``merged_offsets[j + 1]``.

    Args:
        merged_offsets: ``[batch + 1]`` merged row offsets.
        prompt_offsets: ``[batch + 1]`` prompt row offsets.
        verify_lengths: ``[batch]`` per-row live draft counts.
        batch_dim: The batch's dimension.

    Returns:
        ``[batch]`` merged offsets of each row's last live row plus one,
        in the merged offsets' dtype.
    """
    starts = ops.rebind(merged_offsets[:-1], [batch_dim])
    lengths = ops.rebind(prompt_offsets[1:], [batch_dim]) - ops.rebind(
        prompt_offsets[:-1], [batch_dim]
    )
    drafts = ops.rebind(verify_lengths.cast(merged_offsets.dtype), [batch_dim])
    return starts + lengths + drafts


def prefix_row_indices(
    starts: TensorValue, lengths: TensorValue, slots: TensorValue
) -> TensorValue:
    """Returns the merged rows of each row's verify prefix, flattened.

    Row r's slot t reads ``starts[r] + min(t, k_r)``: the row's ``k_r + 1``
    prefix rows in ascending order, with slots past ``k_r`` repeating the
    last one. ``slots`` must ascend from 0, since a descending range reads
    each row's window newest first and reverses the verify block.

    Args:
        starts: ``[rows, 1]`` int64 first prefix row of each row, its end
            less ``k_r + 1``, in the frame the rows are gathered from.
        lengths: ``[rows, 1]`` int64 per-row verified draft counts ``k_r``.
        slots: ``[N]`` int64 slots, ascending from 0.

    Returns:
        ``[rows * N]`` int64 row indices.
    """
    return ops.reshape(starts + ops.min(slots, lengths), (-1,))


def merge_draft_prefixes(
    prompt_tokens: TensorValue,
    prompt_offsets: TensorValue,
    draft_tokens: TensorValue,
    verify_lengths: TensorValue,
    total: Dim,
    data_parallel_splits: TensorValue | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Merges prompt tokens with each row's chosen prefix of draft tokens.

    The caller's graph must name its batch dim ``batch_size``; the reused
    row plan reads that dim.

    Without ``data_parallel_splits`` the live drafts compact: row ``j``'s
    drafts start at the live sum before it. With the splits the layout
    anchors instead: every replica's first row sits at its mirror slot
    ``first_row * width``, so the merged offsets equal the host mirror at
    every replica boundary. Each replica's unspent budget pads its rows
    as filler behind their live drafts, earliest rows first, and no row's
    drafts span more than ``K`` slots, so every decode row stays inside
    the verify window. The filler repeats the last live draft at or
    before it.

    Args:
        prompt_tokens: The prompt tokens of shape [S].
        prompt_offsets: The prompt offsets of shape [B+1], uint32.
        draft_tokens: The draft tokens of shape [B, K]; the output keeps
            this dtype.
        verify_lengths: Per-row draft counts of shape [B], int32. Each
            count is in ``0..=K``; each replica's counts sum to at most
            its packed budget. Without ``data_parallel_splits`` the
            unspent budget is a tail past the last offset.
        total: The packed draft width. The merged tensor holds this many
            draft rows.
        data_parallel_splits: The CPU int64 ``[dp + 1]`` row boundaries
            input; given for the anchored layout, ``None`` for the
            compacted one.

    Returns:
        A tuple of three tensors:
            - The merged tokens of shape [S + total].
            - The merged offsets of shape [B+1].
            - The merged live ends of shape [B], as
              :func:`merged_live_ends` returns them.
    """
    device = prompt_tokens.device
    K = _shape_to_scalar(draft_tokens.shape[1], device, dtype=DType.int64)
    flat_drafts = ops.reshape(draft_tokens, shape=(-1,))
    if data_parallel_splits is None:
        # The compacted plan: the live drafts run back to back.
        rows, draft_offsets = _row_plan(
            None,
            K - 1,
            verify_lengths.cast(DType.int64),
            flat_drafts.shape[0],
            total,
            device,
        )
    else:
        # The anchored plan seats every replica's first row at its mirror
        # slot; the width derivation below is correct while total = batch * w.
        batch = draft_tokens.shape[0]
        width = _shape_to_scalar(total, device, dtype=DType.int64) // (
            _shape_to_scalar(batch, device, dtype=DType.int64)
        )
        first_row, replica_end = replica_row_bounds(
            batch, data_parallel_splits, device
        )
        rows, draft_offsets = _row_plan(
            None,
            K - 1,
            verify_lengths.cast(DType.int64),
            flat_drafts.shape[0],
            total,
            device,
            first_row=first_row,
            width=width,
            replica_end=replica_end,
        )
    packed = ops.gather(flat_drafts, rows, axis=0)

    merged_tokens, merged_offsets = merge_ragged_tensors(
        prompt_tokens,
        prompt_offsets,
        packed,
        draft_offsets.cast(DType.uint32).rebind([prompt_offsets.shape[0]]),
        padded_b=True,
    )
    return (
        merged_tokens,
        merged_offsets,
        merged_live_ends(merged_offsets, prompt_offsets, verify_lengths),
    )


def merged_offsets_on_mesh(
    per_device: Sequence[Tensor | TensorValue], mesh: DeviceMesh
) -> Tensor:
    """Returns the driver's per-device merged offsets as one replicated tensor.

    The driver already broadcast them, so a verify that reads this tensor
    runs no collective of its own.
    """
    return Tensor.from_shard_values(
        list(per_device), DeviceMapping.replicated(mesh)
    )


def replica_axis(mesh: DeviceMesh, degree: int) -> int | None:
    """Returns the mesh axis that splits the data-parallel replicas.

    Frames, and the join of the replicas' logits, treat the replicas as
    consecutive device groups. On a mesh with several axes the replicas are
    the leading axis, which is the only layout accepted: an axis named ``dp``
    must lead, and with no ``dp`` name no other axis may have as many devices
    as there are replicas, or the leading axis could not be told from it. A
    flat mesh holds one device per replica, without an axis for them, so it
    gives ``None``.

    Args:
        mesh: The mesh the replicas run on.
        degree: The number of data-parallel replicas.

    Returns:
        ``0`` for the leading replica axis, or ``None`` on a flat mesh or
        without replicas.

    Raises:
        ValueError: If ``degree`` doesn't divide the mesh's devices, a flat
            mesh gives a replica several devices, or a multi-axis mesh
            doesn't lead with the replicas or leaves them ambiguous.
    """
    if degree <= 1:
        return None
    if mesh.num_devices % degree:
        raise ValueError(
            f"{degree} replicas must evenly divide the {mesh.num_devices} "
            "devices"
        )
    if mesh.ndim < 2:
        if mesh.num_devices != degree:
            raise ValueError(
                f"a flat mesh holds one device per replica, got "
                f"{mesh.num_devices} devices for {degree} replicas; name a "
                "leading dp axis"
            )
        return None
    shape, names = mesh.mesh_shape, mesh.axis_names
    named = [i for i, name in enumerate(names) if name == "dp"]
    if named:
        valid = named == [0] and shape[0] == degree
    else:
        valid = shape[0] == degree and degree not in shape[1:]
    if not valid:
        raise ValueError(
            f"{degree} data-parallel replicas must be the leading axis of "
            f"the mesh, and a dp axis must lead, got shape {shape} with "
            f"axes {names}"
        )
    return 0


def replica_frame_mapping(mesh: DeviceMesh, degree: int) -> DeviceMapping:
    """Returns how per-replica frames lie on ``mesh``.

    Every device of a replica holds its replica's frame, so the frames are
    replicated except along the replica axis. A flat mesh keeps one
    ``Unknown`` axis.
    """
    axis = replica_axis(mesh, degree)
    if axis is None:
        return DeviceMapping(mesh, (Unknown(),) * mesh.ndim)
    return DeviceMapping(
        mesh,
        tuple(
            Unknown() if index == axis else Replicated()
            for index in range(mesh.ndim)
        ),
    )


def _same_mesh(a: DeviceMesh, b: DeviceMesh) -> bool:
    return (
        a.devices == b.devices
        and a.mesh_shape == b.mesh_shape
        and a.axis_names == b.axis_names
    )


def _require_mesh(tensor: Tensor, mesh: DeviceMesh, what: str) -> None:
    if not tensor.is_distributed:
        raise ValueError(f"{what} must be distributed over the mesh")
    if not _same_mesh(tensor.mapping.mesh, mesh):
        raise ValueError(
            f"{what} sit on another mesh or device order than the mesh the "
            "rows are built on"
        )


def _reject_unrowed(tensor: Tensor, what: str) -> None:
    for placement in tensor.mapping.placements:
        if isinstance(placement, Partial) or (
            isinstance(placement, Sharded) and placement.axis != 0
        ):
            raise ValueError(
                f"{what} must hold whole rows, got {tensor.mapping}"
            )


def check_replicated(tensor: Tensor, mesh: DeviceMesh, what: str) -> None:
    """Checks that every device of ``mesh`` holds all of ``tensor``.

    Args:
        tensor: A distributed per-request tensor of the whole batch.
        mesh: The mesh it must sit on.
        what: The tensor's name, for the error.

    Raises:
        ValueError: If it is not distributed, sits on another mesh or device
            order, or is split, partial or unknown on any axis.
    """
    _require_mesh(tensor, mesh, what)
    _reject_unrowed(tensor, what)
    if not tensor.mapping.is_fully_replicated:
        raise ValueError(
            f"{what} must hold the whole batch on every device, got "
            f"{tensor.mapping}"
        )


def check_replica_frame(
    tensor: Tensor, mesh: DeviceMesh, degree: int, what: str
) -> None:
    """Checks that ``tensor`` holds each replica's own frame.

    Args:
        tensor: A distributed tensor with one frame per replica.
        mesh: The mesh the replicas run on.
        degree: The number of data-parallel replicas.
        what: The tensor's name, for the error.

    Raises:
        ValueError: If it sits on another mesh or device order, holds
            partial or non-row shards, or doesn't split along the replica
            axis only.
    """
    _require_mesh(tensor, mesh, what)
    _reject_unrowed(tensor, what)
    axis = replica_axis(mesh, degree)
    placements = tensor.mapping.placements
    if axis is None:
        valid = not tensor.mapping.is_fully_replicated
    else:
        valid = all(
            isinstance(placement, Replicated) == (index != axis)
            for index, placement in enumerate(placements)
        )
    if not valid:
        raise ValueError(
            f"{what} must hold each replica's own frame, split along the "
            f"replica axis only, got {tensor.mapping}"
        )


def check_row_partition(
    tensor: Tensor, mesh: DeviceMesh, what: str, degree: int = 1
) -> None:
    """Checks that ``tensor`` holds whole rows, split as the replicas are.

    Args:
        tensor: Hidden states, a capture, rows or logits before a join.
        mesh: The mesh the rows' replicas run on.
        what: The tensor's name, for the error.
        degree: The number of data-parallel replicas. With several the rows
            split along the replica axis only, and with one every device
            holds them all.

    Raises:
        ValueError: If ``degree`` is not positive, a single-device tensor
            is not on a one-device mesh's device, or a distributed tensor
            sits on another mesh, device order or axes, holds partial sums
            or feature or vocabulary shards, or splits other than the
            replicas do.
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")
    if not tensor.is_distributed:
        if mesh.num_devices != 1 or tensor.device != mesh.devices[0]:
            raise ValueError(
                f"{what} must be distributed over the mesh, or sit on the "
                "device of a one-device mesh"
            )
        return
    _require_mesh(tensor, mesh, what)
    _reject_unrowed(tensor, what)
    axis = replica_axis(mesh, degree)
    if degree == 1:
        valid = tensor.mapping.is_fully_replicated
    else:
        valid = all(
            isinstance(placement, (Sharded, Unknown))
            if index == (axis or 0)
            else isinstance(placement, Replicated)
            for index, placement in enumerate(tensor.mapping.placements)
        )
    if not valid:
        raise ValueError(
            f"{what} must split along the replica axis only, with whole "
            f"rows on each replica's devices, got {tensor.mapping}"
        )


def _check_verify_placement(
    offsets: Tensor,
    lengths: Tensor | None,
    live_ends: Tensor | None,
    *,
    degree: int,
    mesh: DeviceMesh | None,
    local_offsets: Tensor | None,
    local_frame: bool,
) -> None:
    """Validates every distributed input of :func:`verify_rows`."""
    local_mesh = None if local_offsets is None else local_offsets.mapping.mesh
    base = (
        local_mesh
        if local_mesh is not None
        else offsets.mapping.mesh
        if offsets.is_distributed
        else mesh
    )
    if mesh is not None and base is not None and not _same_mesh(mesh, base):
        raise ValueError(
            "the mesh and the offsets' mesh differ in devices, order or axes"
        )
    local_path = local_offsets is not None and (
        local_frame or (lengths is None and live_ends is None)
    )
    if local_offsets is not None and local_mesh is not None:
        check_replica_frame(local_offsets, local_mesh, degree, "local offsets")
    if base is None:
        for what, extra in (
            ("the batch's lengths", lengths),
            ("the batch's live ends", live_ends),
        ):
            if extra is not None and extra.is_distributed:
                raise ValueError(
                    f"{what} are distributed but the offsets and the mesh "
                    "are not"
                )
        return
    # Only the alias of the local offsets is exempt from the global check.
    if offsets.is_distributed and not (local_path and offsets is local_offsets):
        check_replicated(offsets, base, "the batch's offsets")
    if live_ends is not None:
        if local_frame and local_offsets is not None:
            check_replica_frame(live_ends, base, degree, "local live ends")
        elif live_ends.is_distributed:
            check_replicated(live_ends, base, "the batch's live ends")
    if lengths is not None and lengths.is_distributed:
        check_replicated(lengths, base, "the batch's lengths")


def verify_rows(
    offsets: Tensor,
    count: Tensor | int,
    *,
    lengths: Tensor | None = None,
    live_ends: Tensor | None = None,
    splits: Tensor | None = None,
    degree: int = 1,
    mesh: DeviceMesh | None = None,
    name: str = "verify_rows_flat",
    local_offsets: Tensor | None = None,
    local_frame: bool = False,
    broadcast_range: bool = False,
) -> Tensor:
    """Returns the fused ``VERIFY`` rows of a batch, built in the graph.

    Every request keeps ``count`` rows, the same width for all of them, so
    the rows stay a fixed size for a graph capture. A shorter request
    repeats its last live row.

    Without ``lengths`` and ``live_ends`` every request spans at least
    ``count`` rows, because the merge appends the step's drafts to each
    prompt row. The rows are then each request's trailing ``count``, with no
    clamp. The rows are ``int64``. A plain step, whose requests may be
    shorter than ``count``, uses :func:`plain_verify_rows` instead.

    Without ``lengths`` a request keeps the ``count`` rows that end at its
    live end. With ``lengths`` it keeps its ``k + 1`` prefix rows, where
    ``k`` is its own verified draft count: slot ``t`` reads
    ``live_end - (k + 1) + min(t, k)``.

    Under data parallelism (``degree > 1``) ``offsets``, ``lengths`` and
    ``live_ends`` are the whole batch's. Each replica cuts its own requests
    out with ``splits``, rebases them to its local row space and builds its
    own rows, so the result is one frame per replica.

    Args:
        offsets: The ragged batch's row offsets, one more than its requests.
            Replicated over ``mesh`` or on one device.
        count: The rows per request, ``K + 1``. A one-element ``int64`` CPU
            tensor, a scalar of its width, or an ``int``.
        lengths: Each request's verified draft count, ``[requests]``.
        live_ends: Each request's last live row plus one in the frame of
            ``offsets``, ``[requests]``, when a merge parks filler behind
            it. Without it the request ends at its span end.
        splits: The first request of each replica, then the batch size, as
            a CPU ``int64`` tensor. Needed when ``degree > 1``.
        degree: The number of data-parallel replicas.
        mesh: The mesh the rows are built on: a replicated batch, and every
            replica. ``None`` for the mesh of ``offsets``, or the one device
            of single-device ``offsets``. Needed when ``degree > 1``.
        local_offsets: Each replica's own row offsets, one shard per device,
            when ``degree > 1``. Without ``lengths`` and ``live_ends`` each
            replica builds its rows from them, and ``offsets``, ``splits``
            and ``mesh`` go unused.
        local_frame: With ``local_offsets``, ``live_ends`` is already each
            replica's own, in its local frame and one shard per device, so
            nothing broadcasts the global offsets or live ends. ``lengths``
            stay the whole batch's, cut by ``splits``, which are needed then.
        name: The symbolic length of the flat rows, for a replicated or
            single-device batch. A caller that builds several frames in one
            graph names each one apart. A per-replica result ignores it.
        broadcast_range: Where the width's range is built on a mesh.
            ``True`` builds it once on the first device and broadcasts it;
            ``False`` builds it on every device, as the caller's path did
            before. The choice is the caller's, independent of how
            ``offsets`` are placed, so each path keeps its operations.

    Returns:
        The flat ``int64`` rows, one frame per replica when
        ``degree > 1``.

    Raises:
        ValueError: If ``degree`` is below one, or above one without
            ``splits`` and a mesh, or it doesn't divide the mesh's devices,
            or a multi-axis mesh doesn't lead with the replicas.
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")
    local = degree > 1 and local_offsets is not None
    effective = (
        local_offsets.mapping.mesh
        if degree > 1 and local_offsets is not None
        else offsets.mapping.mesh
        if offsets.is_distributed
        else mesh
    )
    if degree > 1 and effective is not None:
        replica_axis(effective, degree)
    _check_verify_placement(
        offsets,
        lengths,
        live_ends,
        degree=degree,
        mesh=mesh,
        local_offsets=local_offsets if degree > 1 else None,
        local_frame=local_frame,
    )
    if local and lengths is None and live_ends is None:
        assert local_offsets is not None
        local_mesh = local_offsets.mapping.mesh
        steps = _verify_steps(
            count, per_slot=False, like=local_mesh, broadcast=broadcast_range
        )

        def fixed_frame(shard: Tensor, steps: Tensor) -> Tensor:
            return _request_rows(shard, steps, None, None)

        return F.call_on_mesh(
            fixed_frame,
            local_mesh,
            out_specs=replica_frame_mapping(local_mesh, degree),
        )(local_offsets, steps)
    if degree == 1 and mesh is not None and not offsets.is_distributed:
        # Built on the mesh, the rows reach a tail on that mesh without a
        # later broadcast of their own.
        offsets = place_on_mesh(offsets, mesh)
    if offsets.is_distributed:
        mesh = offsets.mapping.mesh
    if degree == 1:
        if mesh is not None and offsets.is_distributed:
            lengths, live_ends = (
                _on_mesh(lengths, mesh),
                _on_mesh(live_ends, mesh),
            )
        steps = _verify_steps(
            count,
            per_slot=lengths is not None,
            like=mesh if mesh is not None else offsets,
            broadcast=broadcast_range,
        )
        # The flat length is the batch's request count times the count,
        # which the graph cannot name alone; callers name each frame apart.
        return F.rebind(
            _request_rows(offsets, steps, lengths, live_ends),
            [name],
            "a verify frame holds the count of rows for every request",
        )
    local_rows = local and local_frame
    if local_rows:
        assert local_offsets is not None
        if splits is None:
            raise ValueError("local-frame verify rows need the replica splits")
        mesh = local_offsets.mapping.mesh
        steps = _verify_steps(
            count,
            per_slot=lengths is not None,
            like=mesh,
            broadcast=broadcast_range,
        )
        lengths = _on_mesh(lengths, mesh)
        offsets = local_offsets
    else:
        if splits is None or mesh is None:
            raise ValueError(
                "data-parallel verify rows need the replica splits and the mesh"
            )
        offsets = place_on_mesh(offsets, mesh)
        lengths = _on_mesh(lengths, mesh)
        live_ends = _on_mesh(live_ends, mesh)
        steps = _verify_steps(
            count,
            per_slot=lengths is not None,
            like=mesh,
            broadcast=broadcast_range,
        )
    group_size = mesh.num_devices // degree

    def replica_frame(
        offsets: Tensor,
        steps: Tensor,
        lengths: Tensor | None,
        live_ends: Tensor | None,
        replica: int,
    ) -> Tensor:
        # The scalar-index lowering compares its index with an int64 maximum,
        # which fails for an int32 split, so the bounds are int64.
        first = splits[replica].cast(DType.int64)
        last = splits[replica + 1].cast(DType.int64)
        requests = f"verify_requests_{replica}"

        def cut_lengths() -> Tensor | None:
            if lengths is None:
                return None
            return F.slice_tensor(lengths, [(slice(first, last), requests)])

        if local_rows:
            # The offsets and live ends are already in the replica's frame.
            return _request_rows(offsets, steps, cut_lengths(), live_ends)
        # Rebase in the batch's own dtype and widen only the local result,
        # so no whole-batch cast runs on every device.
        base = F.slice_tensor(offsets, [(slice(first, first + 1), 1)])
        # Adaptive rows come from the live ends and lengths alone, so the
        # rebased offsets are built only where the arithmetic reads them.
        rebased = None
        if lengths is None or live_ends is None:
            # The last split is the batch size, so ``last + 1`` is the
            # offsets' end; an open stop would lower to an int64 maximum.
            rebased = (
                F.slice_tensor(
                    offsets,
                    [(slice(first, last + 1), f"verify_offsets_{replica}")],
                )
                - base
            ).cast(DType.int64)
        local_ends = None
        if live_ends is not None:
            origin = (
                base
                if live_ends.dtype == offsets.dtype
                else base.cast(live_ends.dtype)
            )
            local_ends = (
                F.slice_tensor(live_ends, [(slice(first, last), requests)])
                - origin
            ).cast(DType.int64)
        return _request_rows(rebased, steps, cut_lengths(), local_ends)

    return F.call_on_mesh(
        replica_frame,
        mesh,
        out_specs=replica_frame_mapping(mesh, degree),
    )(
        offsets,
        steps,
        lengths,
        live_ends,
        PerShard([index // group_size for index in range(mesh.num_devices)]),
    )


def plain_verify_rows(
    offsets: Tensor,
    count: Tensor | int,
    *,
    name: str = "verify_rows_flat",
    broadcast_range: bool = False,
) -> Tensor:
    """Returns the rows of a plain ``VERIFY`` step, as the host builds them.

    A request shorter than ``count`` repeats its own last row, the padding of
    :func:`~max.pipelines.lib.output_tail.build_logit_rows` and Mach's frame
    builder, so a step with short requests keeps the host's rows. The rows
    are ``int64``.

    Args:
        offsets: The ragged batch's row offsets, replicated or on one device.
        count: The rows per request, as in :func:`verify_rows`.
        name: The symbolic length of the flat rows.
        broadcast_range: Where the range is built on a mesh, as in
            :func:`verify_rows`.

    Returns:
        The flat ``int64`` rows.
    """
    return verify_rows(
        offsets,
        count,
        live_ends=offsets[1:],
        name=name,
        broadcast_range=broadcast_range,
    )


def _on_mesh(tensor: Tensor | None, mesh: DeviceMesh) -> Tensor | None:
    # The graph's per-request tensors arrive on one device, which a mesh's
    # per-device body cannot read.
    return None if tensor is None else place_on_mesh(tensor, mesh)


def place_on_mesh(tensor: Tensor, mesh: DeviceMesh) -> Tensor:
    """Returns ``tensor`` on every device of ``mesh``, broadcast once."""
    if tensor.is_distributed:
        return tensor
    if mesh.num_devices > 1:
        return F.distributed_broadcast(tensor, mesh)
    return tensor.to(mesh)


def _width(count: Tensor | int) -> Tensor | int:
    # A scalar is already the width, read once outside a per-device body.
    return count if isinstance(count, int) or count.rank == 0 else count[0]


def _verify_steps(
    count: Tensor | int,
    *,
    per_slot: bool,
    like: Tensor | DeviceMesh,
    broadcast: bool,
) -> Tensor:
    """Builds the range a frame's rows step along.

    Args:
        count: The rows per request.
        per_slot: ``True`` for ``0..count-1`` (a per-row length caps each
            request), ``False`` for ``count..1`` (a distance from the end).
        like: The mesh the rows are built on, or a tensor whose placement
            the range takes.
        broadcast: ``True`` builds one range on the first device and
            broadcasts it to the mesh, as the driver's gathers did.
            ``False`` builds the range on every device, as the model's own
            trailing gather did. A one-device placement has no difference.

    Returns:
        The ``int64`` range.
    """
    width = _width(count)
    out_dim = None if isinstance(count, int) else "return_n_logits_range"
    start, stop, step = (0, width, 1) if per_slot else (width, 0, -1)
    target = like.mapping.mesh if isinstance(like, Tensor) else like
    if not broadcast or target.num_devices == 1:
        return F.range(
            start,
            stop,
            step,
            out_dim=out_dim,
            dtype=DType.int64,
            device=like.mapping if isinstance(like, Tensor) else like,
        )
    values = F.range(
        start,
        stop,
        step,
        out_dim=out_dim,
        dtype=DType.int64,
        device=target.devices[0],
    )
    return F.distributed_broadcast(values, target)


def _request_rows(
    offsets: Tensor | None,
    steps: Tensor,
    lengths: Tensor | None,
    live_ends: Tensor | None,
) -> Tensor:
    """Returns each request's verify rows over one frame, flattened.

    ``steps`` is :func:`_verify_steps`' range, per slot exactly when
    ``lengths`` is given.
    """
    if lengths is None and live_ends is None:
        assert offsets is not None
        return (offsets[1:].unsqueeze(-1) - steps).reshape([-1])
    if live_ends is None:
        assert offsets is not None
        ends = offsets[1:]
    else:
        ends = live_ends
    ends = ends.cast(DType.int64).unsqueeze(-1)
    if lengths is None:
        assert offsets is not None
        starts = offsets[:-1].cast(DType.int64).unsqueeze(-1)
        if live_ends is not None:
            starts = F.rebind(
                starts, ends.shape, "the offsets' requests are the live ends'"
            )
        selected = ends - steps
        rows = F.where(selected >= starts, selected, ends - 1)
    else:
        # The offsets' extent and the lengths agree at runtime; the symbolic
        # dims do not, so rebind before the elementwise ops.
        ends = F.rebind(
            ends, [*lengths.shape, 1], "the offsets' requests are the lengths'"
        )
        k = lengths.cast(DType.int64).unsqueeze(-1)
        rows = ends - (k + 1) + F.min(steps, k)
    return rows.reshape([-1])
