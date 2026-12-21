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
"""The shared ModuleV3 output tail: logits rows and hidden-state taps."""

from __future__ import annotations

import enum
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
from max import functional as F
from max import tree
from max.driver import Buffer, Device
from max.dtype import DType
from max.graph import BufferType, DeviceRef, SymbolicDim, TensorType
from max.nn import Module, TransparentModule
from max.nn.common_layers.lm_head import gather_replica_rows
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.speculative.draft_prefix import (
    check_replica_frame,
    check_replicated,
    check_row_partition,
    place_on_mesh,
    plain_verify_rows,
    replica_frame_mapping,
)
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)

if TYPE_CHECKING:
    from .interfaces.arch_config import TailRowsConfig

__all__ = [
    "AllRows",
    "Join",
    "LastRows",
    "LogitRowsArg",
    "LogitsHead",
    "TailOutputs",
    "TailRows",
    "TapRecorder",
    "VerifyRows",
    "build_logit_rows",
    "concat_taps",
    "finish_logits",
    "float32_logits",
    "gather_per_shard",
    "gather_vocabulary",
    "host_logit_rows",
    "no_norm",
    "replica_last_rows",
    "resolve_logit_rows",
    "rows_arguments",
    "rows_tensor",
    "tap_outputs",
    "unified_tail",
    "without_last_rows_input",
]

_Project = Callable[[Tensor], Tensor]


def float32_logits(logits: Tensor) -> Tensor:
    """Returns ``logits`` as float32, the dtype a sampler reads."""
    return logits.cast(DType.float32)


class TailOutputs(NamedTuple):
    """The logits, one tensor per declared tap, and the per-request state."""

    logits: Tensor
    """The rows the sampler reads, finished by :meth:`LogitsHead.finish`: on
    the first device, converted and scaled."""

    hidden_states: Sequence[Tensor] = ()
    """One tensor per declared tap, in declared order."""

    state: Sequence[Tensor] = ()
    """The per-request state the decoder carries to its next step."""

    replica_logits: Sequence[Tensor] = ()
    """Each data-parallel replica's own logits on its first device, for a
    verify whose driver judges the drafts where the rows live. They are
    already selected and scaled by :meth:`LogitsHead.scaled`, and a replica
    head may also cast and mask them."""


class Join(enum.Enum):
    """Where a data-parallel head joins the replicas' rows."""

    ROWS = "rows"
    """Gather every replica's rows first; the head sees the whole batch."""

    LOGITS = "logits"
    """The head's ``project`` takes each replica's rows and returns each
    replica's own logits, still on its devices. The tail concatenates them on
    the first device, in replica order, then applies ``convert``."""


@dataclass(frozen=True)
class TailRows:
    """The row kind and data-parallel degree of a tail.

    For a caller whose config does not carry them (:class:`TailRowsConfig`).
    """

    logit_row_kind: LogitRows
    """The rows the head projects."""

    data_parallel_degree: int = 1
    """The number of data-parallel replicas."""


@dataclass(frozen=True)
class LogitsHead:
    """The norm, projection and scaling that turn hidden rows into logits.

    Build it inside ``forward``, from the module's weights, so a traced copy
    of the module projects with its own weights.
    """

    norm: _Project | None
    """The final norm, applied to the rows before ``project``. ``None`` for a
    head whose projection norms internally; a normalized tap then needs
    ``tap_norm``."""

    project: _Project
    """Maps normed rows to logits."""

    join: Join = Join.ROWS
    """Where a data-parallel head joins the replicas' rows."""

    scaling: float = 1.0
    """The divisor of the float32 logits, applied after the projection."""

    replica: Callable[[Tensor], Sequence[Tensor]] | None = None
    """Scores a data-parallel verify's normed rows, returning each replica's
    own logits on its first device."""

    tap_norm: _Project | None = None
    """The norm a normalized tap applies, when it differs from ``norm``."""

    convert: _Project = float32_logits
    """The final conversion, applied after the tail selects the first
    device's complete logits, so ``project`` returns them unconverted. It
    casts to float32 by default."""

    place_rows: _Project | None = None
    """Places each replica's gathered rows where ``project`` reads them, in
    place of joining every replica's rows on every device. Under data
    parallelism with ``Join.ROWS`` only."""

    def __post_init__(self) -> None:
        if self.place_rows is not None and self.join is not Join.ROWS:
            raise ValueError("place_rows replaces the row join of Join.ROWS")

    def normed(self, rows: Tensor) -> Tensor:
        """Returns ``rows`` through the head's norm, if it has one."""
        return rows if self.norm is None else self.norm(rows)

    def scaled(self, logits: Tensor) -> Tensor:
        """Returns ``logits`` divided by the head's scaling."""
        return scale_logits(logits, self.scaling)

    def __call__(self, rows: Tensor) -> Tensor:
        """Returns the unfinished logits of ``rows``: normed and projected.

        :meth:`finish` selects, converts and scales them.
        """
        return self.project(self.normed(rows))

    def finish(self, logits: Tensor) -> Tensor:
        """Returns the sampler's logits, from complete ``logits``."""
        return finish_logits(logits, convert=self.convert, scaling=self.scaling)


def no_norm(rows: Tensor) -> Tensor:
    """Returns ``rows`` unchanged, the norm of a model that has none."""
    return rows


def scale_logits(logits: Tensor, scaling: float) -> Tensor:
    """Returns ``logits`` divided by ``scaling``, or unchanged for ``1.0``."""
    return logits if scaling == 1.0 else logits / scaling


def gather_vocabulary(logits: Tensor) -> Tensor:
    """Returns ``logits`` with a vocabulary split over devices gathered.

    The gather is the one :meth:`~max.tensor.Tensor.to` runs: only the
    mesh axes that split the last dim become replicated, and an axis of one
    device relabels without communication. Logits that are not split over the
    vocabulary come back unchanged.

    Args:
        logits: The projected rows, whole or split over the vocabulary.

    Returns:
        The logits, replicated over the axes that split the vocabulary.
    """
    if not logits.is_distributed or logits.mesh.num_devices == 1:
        return logits
    vocab = logits.rank - 1
    placements = logits.mapping.placements
    split = [
        isinstance(placement, Sharded) and placement.axis % logits.rank == vocab
        for placement in placements
    ]
    if not any(split):
        return logits
    return logits.to(
        DeviceMapping(
            logits.mesh,
            tuple(
                Replicated() if vocab_split else placement
                for placement, vocab_split in zip(
                    placements, split, strict=True
                )
            ),
        )
    )


def finish_logits(
    logits: Tensor,
    *,
    convert: _Project | None = None,
    scaling: float = 1.0,
) -> Tensor:
    """Returns the logits a sampler reads, from complete logits.

    The caller has projected the rows, gathered the vocabulary (see
    :func:`gather_vocabulary`) and joined the replicas. This picks the first
    device's copy, converts it, then divides it by ``scaling``, in that order.

    Args:
        logits: Complete logits, whole or replicated over the mesh.
        convert: The conversion applied to the selected logits.
        scaling: The divisor of the converted logits.

    Returns:
        The logits on the first device.

    Raises:
        ValueError: If ``logits`` are distributed and not replicated, such as
            a vocabulary split or a partial sum, so device 0 holds a part.
    """
    if logits.is_distributed:
        if not logits.mapping.is_fully_replicated:
            raise ValueError(
                "gather the vocabulary and join the replicas before "
                f"finishing logits, got {logits.mapping}"
            )
        logits = logits.local_shards[0]
    if convert is not None:
        logits = convert(logits)
    return scale_logits(logits, scaling)


class TapRecorder:
    """Records the hidden state each tapped layer returns.

    Wrap the layer loop with it: call it with each layer's index and output.
    A tap on a negative layer reads ``final`` when set, else the stack's
    last hidden state.
    """

    def __init__(
        self,
        taps: Sequence[TapSpec],
        *,
        final: Tensor | Callable[[], Tensor] | None = None,
    ) -> None:
        self.taps = tuple(taps)
        self.layers = tuple(
            sorted(
                {
                    layer
                    for tap in self.taps
                    for layer in tap.layers
                    if layer >= 0
                }
            )
        )
        self.final = final
        self._records: dict[int, Tensor] = {}

    def __call__(self, layer: int, hidden: Tensor) -> Tensor:
        """Records ``hidden`` when ``layer`` is tapped and returns it."""
        if layer in self.layers:
            self._records[layer] = hidden
        return hidden

    def captures(self, h: Tensor) -> tuple[Tensor, ...]:
        """Returns one capture per tap layer, in tap order.

        Args:
            h: The stack's last hidden state, read by a negative layer when
                no ``final`` is set.

        Raises:
            ValueError: If a tapped layer was never recorded.
        """
        final = self.final
        reads_final = any(
            layer < 0 for tap in self.taps for layer in tap.layers
        )
        if final is None or not reads_final:
            # A callable ``final`` can add graph ops, so only a tap that reads
            # the final capture evaluates it.
            final = h
        elif not isinstance(final, Tensor):
            final = final()
        captures: list[Tensor] = []
        for tap in self.taps:
            for layer in tap.layers:
                capture = final if layer < 0 else self._records.get(layer)
                if capture is None:
                    raise ValueError(
                        f"the tap over layers {tap.layers} needs one capture"
                        " per layer"
                    )
                captures.append(capture)
        return tuple(captures)


def _last_row_indices(offsets: Tensor) -> Tensor:
    # No cast: a gather takes the offsets' own dtype.
    return offsets[1:] - 1


@tree.dataclass(frozen=True)
@dataclass(frozen=True)
class LastRows:
    """Marks a ``LAST`` step whose rows come from the row offsets.

    The graph takes no rows input for it, so a decode-only step stages and
    copies nothing for its rows.
    """

    offsets: Tensor
    """The ragged batch's row offsets, one more than its requests."""


@tree.dataclass(frozen=True)
@dataclass(frozen=True)
class VerifyRows:
    """Marks a plain ``VERIFY`` step whose rows come from the row offsets.

    The graph takes the verify width, not the rows, so on a mesh each device
    builds its rows from the offsets it holds, unless ``broadcast_range``
    builds one range and broadcasts it. A request shorter than the width
    repeats its own last row, the padding the host builder applies.
    """

    offsets: Tensor
    """The ragged batch's row offsets, one more than its requests."""

    count: Tensor
    """The rows kept per request, a one-element ``int64`` host tensor."""

    broadcast_range: bool = False
    """Whether the width's range is built once and broadcast over the mesh,
    as the driver's gathers did, or on every device."""


@tree.dataclass(frozen=True)
@dataclass(frozen=True)
class AllRows:
    """Marks an ``ALL`` step, which takes no rows input.

    Every row of the hidden states is projected, so nothing carries indices.
    """


LogitRowsArg = Tensor | LastRows | VerifyRows | AllRows
_ROW_MARKERS = (LastRows, VerifyRows, AllRows)


def _derived_rows(marker: LastRows | VerifyRows, offsets: Tensor) -> Tensor:
    """Derives a marker's rows from ``offsets``, the one place that does."""
    if isinstance(marker, LastRows):
        return _last_row_indices(offsets)
    return plain_verify_rows(
        offsets, marker.count, broadcast_range=marker.broadcast_range
    )


def derived_rows_marker(
    kind: LogitRows,
    offsets: Tensor | None = None,
    count: Tensor | None = None,
    *,
    broadcast_range: bool = False,
) -> LastRows | VerifyRows | AllRows:
    """Returns the marker a graph hands a decoder for rows it builds itself.

    Args:
        kind: The rows the graph derives.
        offsets: The device row offsets, for ``LAST`` and ``VERIFY``.
        count: The verify width, for ``VERIFY``.
        broadcast_range: Whether a ``VERIFY`` range is built once and
            broadcast.

    Returns:
        The marker for the tail or :func:`rows_tensor` to resolve.
    """
    if kind is LogitRows.ALL:
        return AllRows()
    assert offsets is not None
    if kind is LogitRows.LAST:
        return LastRows(offsets)
    assert count is not None
    return VerifyRows(offsets, count, broadcast_range=broadcast_range)


def rows_tensor(logit_rows: LogitRowsArg) -> Tensor:
    """Returns the row indices a decoder gathers outside the tail.

    Args:
        logit_rows: The step's rows, a tensor or the last row of each request.

    Returns:
        The rows as a tensor.
    """
    if isinstance(logit_rows, AllRows):
        raise ValueError("ALL rows are every hidden row, not an index tensor")
    if isinstance(logit_rows, (LastRows, VerifyRows)):
        return _derived_rows(logit_rows, logit_rows.offsets)
    return logit_rows


_R = TypeVar("_R")


class _DerivedRows(TransparentModule[..., _R]):
    """Runs a model whose ``logit_rows`` argument the graph builds itself."""

    def __init__(
        self,
        model: Module[..., _R],
        rows_at: int,
        offsets_at: int | None,
    ) -> None:
        super().__init__()
        self.model = model
        self.model.name_transparent = True
        self.rows_at = rows_at
        self.offsets_at = offsets_at

    def forward(self, *args: Tensor) -> _R:
        arguments: list[Tensor | LastRows | VerifyRows | AllRows] = list(args)
        if self.offsets_at is None:
            marker = derived_rows_marker(LogitRows.ALL)
        else:
            marker = derived_rows_marker(LogitRows.LAST, args[self.offsets_at])
        arguments.insert(self.rows_at, marker)
        return self.model(*arguments)


def _names_dim(type_: TensorType | BufferType, dtype: DType, name: str) -> bool:
    if not isinstance(type_, TensorType) or type_.dtype != dtype:
        return False
    if len(type_.shape) != 1:
        return False
    dim = type_.shape[0]
    return isinstance(dim, SymbolicDim) and dim.name == name


def without_last_rows_input(
    module: Module[..., _R],
    input_types: Sequence[TensorType | BufferType],
    kind: LogitRows,
) -> tuple[Module[..., _R], list[TensorType | BufferType]]:
    """Drops the ``logit_rows`` input of a graph that builds its own rows.

    The one place every positional-argument decoder gets its last rows from
    the row offsets, and an ``ALL`` step every row from its hidden states, so
    such a step uploads nothing for them. Other kinds and graphs with no rows
    input come back unchanged.

    Args:
        module: The root module, whose ``forward`` takes the rows argument.
        input_types: The graph's input types, rows included.
        kind: The rows the decoder projects.

    Returns:
        The module to compile, and its input types.

    Raises:
        ValueError: If a ``LAST`` graph has no device ``input_row_offsets``
            input to derive the rows from.
    """
    types = list(input_types)
    rows_at = next(
        (
            i
            for i, t in enumerate(types)
            if _names_dim(t, DType.int32, "logit_rows")
        ),
        None,
    )
    if rows_at is None:
        return module, types
    if kind is LogitRows.ALL:
        del types[rows_at]
        return _DerivedRows(module, rows_at, None), types
    if kind is not LogitRows.LAST:
        return module, types
    del types[rows_at]
    offsets_at = next(
        (
            i
            for i, t in enumerate(types)
            if _names_dim(t, DType.uint32, "input_row_offsets_len")
            and t.device != DeviceRef.CPU()
        ),
        None,
    )
    if offsets_at is None:
        raise ValueError(
            "a last-row graph derives its rows from a device "
            "input_row_offsets input, which the graph lacks"
        )
    return _DerivedRows(module, rows_at, offsets_at), types


def host_logit_rows(
    kind: LogitRows,
    input_row_offsets: npt.NDArray[np.integer[Any]],
    device: Device,
    *,
    count: int = 1,
) -> Buffer | None:
    """Builds the step's rows and uploads them, or ``None`` when derived.

    The graph derives ``LAST`` rows from the row offsets and an ``ALL``
    step's rows from its hidden states (:func:`without_last_rows_input`), so
    those steps upload nothing.

    Args:
        kind: The rows the decoder projects.
        input_row_offsets: Each request's start in the batch's rows.
        device: The decoder's first device.
        count: The trailing rows per request, for ``VERIFY``.

    Returns:
        The ``int32`` rows on ``device``, or ``None`` for ``LAST`` and
        ``ALL``.
    """
    if kind is LogitRows.LAST or kind is LogitRows.ALL:
        return None
    rows = build_logit_rows(
        input_row_offsets,
        kind,
        count=count,
    )
    return Buffer.from_numpy(rows).to(device)


def rows_arguments(logit_rows: Buffer | None) -> tuple[Buffer, ...]:
    """Returns the graph argument the rows fill, none when it derives them."""
    return () if logit_rows is None else (logit_rows,)


def replica_last_rows(offsets: Tensor, mesh: DeviceMesh, degree: int) -> Tensor:
    """Returns each replica's ``LAST`` rows, built from its own row offsets.

    The rows come from the offsets already on the replica's devices, so the
    step stages no host buffer and runs no device copy a graph capture would
    have to record.

    Args:
        offsets: Each replica's row offsets, one more than its requests,
            split along the replica axis.
        mesh: The mesh the decoder runs on.
        degree: The number of data-parallel replicas.

    Returns:
        One row per request on each device of its replica, the request's
        last, in the offsets' dtype.

    Raises:
        ValueError: If the offsets are not each replica's own, or the mesh
            doesn't hold the replicas.
    """
    check_replica_frame(offsets, mesh, degree, "the replica row offsets")
    return F.call_on_mesh(
        _last_row_indices,
        mesh,
        out_specs=replica_frame_mapping(mesh, degree),
    )(offsets)


def gather_per_shard(tensor: Tensor, indices: Tensor, *, degree: int) -> Tensor:
    """Returns ``tensor`` gathered by each device's own ``indices``.

    It skips the allgather of the replicas' rows a global gather needs.

    Args:
        tensor: The rows to gather from, one shard per device when
            distributed.
        indices: Each device's row indices, as one tensor placed on the
            rows' mesh. Single-device rows take single-device indices.
        degree: The number of data-parallel replicas. The rows and the
            indices are validated first: whole rows on the mesh, and one
            frame per replica, or the same frame on every device for one
            replica.

    Returns:
        The gathered rows, one shard per device, placed as ``tensor`` is.

    Raises:
        ValueError: If the rows or the indices sit on another mesh, are
            partial or are split wrongly.
    """
    _check_gather(tensor, indices, degree)
    if not tensor.is_distributed:
        return F.gather(tensor, indices, axis=0)
    return Tensor.from_shard_values(
        [
            F.gather(shard, index, axis=0)
            for shard, index in zip(
                tensor.local_shards, indices.local_shards, strict=True
            )
        ],
        tensor.mapping,
    )


def _check_gather(tensor: Tensor, indices: Tensor, degree: int) -> None:
    if not tensor.is_distributed:
        if degree != 1 or indices.is_distributed:
            raise ValueError(
                "single-device rows take one single-device index tensor"
            )
        if tensor.device != indices.device:
            raise ValueError(
                "the rows and the indices sit on different devices: "
                f"{tensor.device} and {indices.device}"
            )
        return
    if not indices.is_distributed:
        raise ValueError("distributed rows take distributed indices")
    mesh = tensor.mapping.mesh
    check_row_partition(tensor, mesh, "the rows", degree)
    if degree == 1:
        check_replicated(indices, mesh, "the indices")
    else:
        check_replica_frame(indices, mesh, degree, "the indices")


def build_logit_rows(
    input_row_offsets: npt.NDArray[np.integer[Any]],
    rows: LogitRows,
    *,
    count: int = 1,
) -> npt.NDArray[np.int32]:
    """Returns the hidden-state rows the head projects this step.

    Args:
        input_row_offsets: Each request's start in the batch's rows.
        rows: Which rows to select.
        count: The trailing rows per request, for ``VERIFY``. A shorter
            request repeats its last row.

    Returns:
        The ``int32`` row indices.
    """
    offsets = np.asarray(input_row_offsets).astype(np.int64)
    return _frame_rows(offsets, rows, count).astype(np.int32)


def _frame_rows(
    input_row_offsets: npt.NDArray[np.int64],
    rows: LogitRows,
    count: int,
) -> npt.NDArray[np.int64]:
    if rows is LogitRows.ALL:
        return np.arange(input_row_offsets[-1], dtype=np.int64)
    ends = input_row_offsets[1:]
    if rows is LogitRows.LAST:
        return ends - 1
    starts = input_row_offsets[:-1]
    trailing = np.arange(-count, 0, dtype=np.int64)
    selected = ends[:, None] + trailing
    # A short request repeats its own last row, not the previous request's.
    return np.where(
        selected < starts[:, None], ends[:, None] - 1, selected
    ).reshape(-1)


def concat_taps(parts: Sequence[Tensor]) -> Tensor:
    """Returns one tap's layers joined on the last axis.

    Args:
        parts: The tapped layers' hidden states, in tap order.
    """
    return parts[0] if len(parts) == 1 else F.concat(parts, axis=-1)


def _checked_taps(
    taps: Sequence[TapSpec],
    input_row_offsets: Tensor | None,
    norm: _Project | None,
) -> None:
    if input_row_offsets is None and any(
        tap.rows is LogitRows.LAST for tap in taps
    ):
        raise ValueError("a last-row tap needs input_row_offsets")
    if norm is None and any(tap.final_norm for tap in taps):
        raise ValueError("a normalized tap needs the model's norm")


def _check_rows_placement(
    h: Tensor, rows: Tensor, *, per_replica: bool, degree: int = 1
) -> None:
    """Checks that ``rows`` sit where a gather from ``h`` reads them.

    Every gather runs this before it pairs shards, so a reversed device
    order, another mesh or the wrong replica partition fails here and not as
    a silent misread.

    Args:
        h: The hidden states the rows index.
        rows: Row indices or row offsets.
        per_replica: ``True`` when each replica must hold its own frame,
            ``False`` when every device must hold the same rows.
        degree: The number of data-parallel replicas. A per-replica frame
            must split along the replica axis only.

    Raises:
        ValueError: If distributed ``rows`` meet single-device ``h``, sit on
            another mesh or device order, or have the wrong partition.
    """
    if not rows.is_distributed:
        if per_replica and h.is_distributed:
            raise ValueError(
                "per-replica rows must be distributed over the hidden "
                "states' mesh"
            )
        return
    if not h.is_distributed:
        raise ValueError("distributed rows can't index single-device states")
    mesh = h.mapping.mesh
    if per_replica:
        check_replica_frame(rows, mesh, degree, "the rows")
    else:
        check_replicated(rows, mesh, "the rows")


def _check_offsets_placement(h: Tensor, offsets: Tensor) -> None:
    """Checks that ``offsets`` sit where gathering from ``h`` reads them."""
    if h.is_distributed and not offsets.is_distributed:
        raise ValueError(
            "the row offsets must be distributed over the hidden states' mesh"
        )
    _check_rows_placement(h, offsets, per_replica=False)
    if not h.is_distributed and offsets.device != h.device:
        raise ValueError(
            "the row offsets sit on another device than the hidden states"
        )


def stage_tail_rows(h: Tensor, logit_rows: Tensor) -> Tensor:
    """Stages the rows on ``h``'s devices, once for every reader of them."""
    _check_rows_placement(h, logit_rows, per_replica=False)
    if not h.is_distributed:
        return logit_rows.to(h.device)
    if not logit_rows.is_distributed:
        # Every device gathers the same rows.
        return place_on_mesh(logit_rows, h.mapping.mesh)
    return logit_rows


def _last_token_rows(tensor: Tensor, input_row_offsets: Tensor) -> Tensor:
    return F.gather(tensor, _last_row_indices(input_row_offsets), axis=0)


def _first_shard(tensor: Tensor) -> Tensor:
    # The sampler and the echo path read device 0's rows.
    return tensor.local_shards[0] if tensor.is_distributed else tensor


def tap_outputs(
    logit_rows: Tensor | None,
    taps: Sequence[TapSpec],
    captures: Sequence[Tensor],
    input_row_offsets: Tensor | None,
    norm: _Project | None,
    *,
    last_token_rows: Callable[[Tensor, Tensor], Tensor] = _last_token_rows,
    join: _Project = _first_shard,
    join_per_device_last: _Project | None = None,
) -> tuple[Tensor, ...]:
    """Returns each tap's rows, one tensor per tap.

    Args:
        logit_rows: The rows a ``VERIFY`` tap reads, or ``None`` when it
            reads every row.
        taps: The declared hidden-state taps.
        captures: One tensor per tap layer, in tap order.
        input_row_offsets: The ragged row offsets, for a ``LAST`` tap.
        norm: The final norm, for a tap that asks for it.
        last_token_rows: Gathers each request's last row of a ``LAST`` tap,
            from the tap and the offsets.
        join: Maps a tap that is not ``per_device`` to the tensor the
            sampler reads.
        join_per_device_last: Maps a ``per_device`` ``LAST`` tap to the
            tensor every device returns. ``None`` returns the tap as is.

    Returns:
        The taps' rows, one tensor per tap.
    """
    captured = iter(captures)
    hidden_states: list[Tensor] = []
    for tap in taps:
        parts = list(islice(captured, len(tap.layers)))
        tensor = concat_taps(parts)
        if tap.rows is LogitRows.LAST:
            assert input_row_offsets is not None
            tensor = last_token_rows(tensor, input_row_offsets)
        elif tap.rows is LogitRows.VERIFY and logit_rows is not None:
            tensor = F.gather(tensor, logit_rows, axis=0)
        if tap.final_norm:
            assert norm is not None
            tensor = norm(tensor)
        if tap.per_device:
            if tap.rows is LogitRows.LAST and join_per_device_last is not None:
                tensor = join_per_device_last(tensor)
            hidden_states.append(tensor)
        else:
            hidden_states.append(join(tensor))
    return tuple(hidden_states)


def _data_parallel_frames(
    h: Tensor,
    logit_rows: LogitRowsArg,
    last_frames: Tensor | None,
    kind: LogitRows,
    degree: int,
) -> Tensor:
    if kind is LogitRows.LAST:
        assert last_frames is not None
        return last_frames
    if isinstance(logit_rows, _ROW_MARKERS):
        raise ValueError(
            "a data-parallel step takes each replica's own frame; "
            "verify_rows builds a verify's and LAST derives its own"
        )
    _check_rows_placement(h, logit_rows, per_replica=True, degree=degree)
    return logit_rows


def join_replica_logits(
    logits: Tensor, degree: int, *, source: Tensor | None = None
) -> Tensor:
    """Concatenates each replica's logits on the mesh's first device.

    Args:
        logits: Each replica's own rows, replicated over its devices.
        degree: The number of data-parallel replicas.
        source: The rows the logits were projected from. When given, the
            logits must sit on its mesh.

    Returns:
        The rows of every replica on the first device, in replica order.

    Raises:
        ValueError: If the logits aren't distributed, sit on another mesh
            than ``source``, split other than by replica, or the mesh
            doesn't hold the replicas as consecutive device groups.
    """
    if not logits.is_distributed:
        raise ValueError("the replicas' logits must be distributed")
    mesh = logits.mesh if source is None else source.mapping.mesh
    check_row_partition(logits, mesh, "the projected logits", degree)
    group = mesh.num_devices // degree
    first = mesh.devices[0]
    return F.concat(
        [logits.local_shards[r * group].to(first) for r in range(degree)],
        axis=0,
    )


def _data_parallel_logits(
    gathered: Tensor,
    head: LogitsHead,
    kind: LogitRows,
    degree: int,
) -> tuple[Tensor, Sequence[Tensor]]:
    if kind is LogitRows.VERIFY and head.replica is not None:
        replicas = tuple(
            head.scaled(logits)
            for logits in head.replica(head.normed(gathered))
        )
        return replicas[0], replicas
    if head.join is Join.ROWS:
        rows = (
            gather_replica_rows(gathered)
            if head.place_rows is None
            else head.place_rows(gathered)
        )
        return head.finish(head(rows)), ()
    joined = join_replica_logits(head(gathered), degree, source=gathered)
    return head.finish(joined), ()


def resolve_logit_rows(
    h: Tensor, logit_rows: LogitRowsArg, input_row_offsets: Tensor | None
) -> Tensor:
    """Returns the rows to gather from ``h``, placed where ``h`` lives.

    A :class:`LastRows` or :class:`VerifyRows` marker derives its rows from
    ``input_row_offsets``, on each device, so no collective runs unless a
    ``VERIFY`` marker broadcasts its range. Explicit rows are the caller's
    own, whatever kind the config names, and are staged once if they are not
    on ``h``'s devices.

    Args:
        h: The final hidden states.
        logit_rows: The rows, or a marker that derives them.
        input_row_offsets: The placed ragged row offsets.

    Returns:
        The row indices.

    Raises:
        ValueError: If a marker meets distributed hidden states without
            distributed ``input_row_offsets``, or distributed rows or any
            offsets sit on another mesh or device than ``h``.
    """
    if isinstance(logit_rows, AllRows):
        raise ValueError(
            "ALL rows are every hidden row, with no indices to resolve"
        )
    if not isinstance(logit_rows, (LastRows, VerifyRows)):
        return stage_tail_rows(h, logit_rows)
    if h.is_distributed and (
        input_row_offsets is None or not input_row_offsets.is_distributed
    ):
        raise ValueError(
            "a row marker on a mesh needs each device's own "
            "input_row_offsets; a broadcast would change the rows"
        )
    offsets = (
        logit_rows.offsets if input_row_offsets is None else input_row_offsets
    )
    _check_offsets_placement(h, offsets)
    return _derived_rows(logit_rows, offsets)


def _check_single_replica(h: Tensor, captures: Sequence[Tensor]) -> None:
    """Rejects hidden states or captures that do not hold whole rows.

    A single-device ``h`` takes captures on its device, or replicated over a
    mesh whose first device is it. A distributed ``h`` and its captures must
    be replicated on one mesh.
    """
    if h.is_distributed:
        mesh = h.mapping.mesh
        check_row_partition(h, mesh, "the hidden states")
        for capture in captures:
            if not capture.is_distributed:
                raise ValueError(
                    "a tap's capture sits on other devices than the "
                    "hidden states"
                )
            check_row_partition(capture, mesh, "a tap's capture")
        return
    for capture in captures:
        if capture.is_distributed:
            mesh = capture.mapping.mesh
            check_row_partition(capture, mesh, "a tap's capture")
            device = mesh.devices[0]
        else:
            device = capture.device
        if device != h.device:
            raise ValueError(
                "a tap's capture sits on other devices than the hidden states"
            )


def unified_tail(
    h: Tensor,
    logit_rows: LogitRowsArg,
    taps: TapRecorder,
    head: LogitsHead,
    *,
    rows: TailRowsConfig | None = None,
    input_row_offsets: Tensor | None = None,
    state: Sequence[Tensor] = (),
) -> TailOutputs:
    """Gathers the step's rows, projects them once and returns the taps.

    Args:
        h: The final hidden states, one row per token. Under data
            parallelism, one shard per device holding its replica's rows.
        logit_rows: The rows to project, in this replica's row space, or
            :class:`LastRows` for each request's last row. Explicit rows win
            except for a data-parallel ``LAST`` step, which always derives
            its frames from the offsets. Otherwise a data-parallel ``ALL``
            step takes :class:`AllRows`, and a ``VERIFY`` step takes each
            replica's frame, as
            :func:`~max.pipelines.speculative.draft_prefix.verify_rows`
            builds it; an ``ALL`` step on one replica takes the hidden
            states.
        taps: The recorder the layers reported to.
        head: Maps the gathered rows to logits.
        rows: The decoder's row configuration, which gives the row kind and
            the data-parallel degree. ``None`` is one replica.
        input_row_offsets: The ragged row offsets, for a ``LAST`` tap.
            Under data parallelism, each device's replica row offsets.
        state: The per-request state the decoder carries to its next step.

    Returns:
        The logits, the taps' rows and the state.

    Raises:
        ValueError: If a tap names a layer with no capture, a ``LAST`` tap
            has no ``input_row_offsets``, a normalized tap has no norm, or a
            data-parallel step lacks what its row kind needs.
    """
    specs = taps.taps
    captures = taps.captures(h)
    tap_norm = head.tap_norm
    if tap_norm is None:
        tap_norm = head.norm
    _checked_taps(specs, input_row_offsets, tap_norm)
    degree = 1 if rows is None else rows.data_parallel_degree
    if degree == 1:
        _check_single_replica(h, captures)
        if any(tap.rows is LogitRows.LAST for tap in specs):
            assert input_row_offsets is not None
            _check_offsets_placement(h, input_row_offsets)
        if isinstance(logit_rows, AllRows):
            # Every hidden row is selected, so no index tensor is gathered.
            staged: Tensor | None = None
            projected = h
        else:
            staged = resolve_logit_rows(h, logit_rows, input_row_offsets)
            projected = F.gather(h, staged, axis=0)
        logits = head.finish(head(projected))
        hidden_states = tap_outputs(
            staged, specs, captures, input_row_offsets, tap_norm
        )
        return TailOutputs(logits, hidden_states, tuple(state))
    assert rows is not None
    kind = rows.logit_row_kind
    if not h.is_distributed or input_row_offsets is None:
        raise ValueError(
            "a data-parallel tail needs per-device hidden states and each "
            "device's replica row offsets"
        )
    if any(tap.rows is LogitRows.VERIFY for tap in specs):
        raise ValueError("a data-parallel tail serves no VERIFY tap")
    mesh = h.mapping.mesh
    check_row_partition(h, mesh, "the hidden states", degree)
    for capture in captures:
        check_row_partition(capture, mesh, "a tap's capture", degree)
    check_replica_frame(
        input_row_offsets, mesh, degree, "the replica row offsets"
    )
    last_tap = any(tap.rows is LogitRows.LAST for tap in specs)
    last_frames = (
        replica_last_rows(input_row_offsets, mesh, degree)
        if kind is LogitRows.LAST or last_tap
        else None
    )
    if kind is LogitRows.ALL and isinstance(logit_rows, AllRows):
        gathered = h
    else:
        frames = _data_parallel_frames(h, logit_rows, last_frames, kind, degree)
        gathered = gather_per_shard(h, frames, degree=degree)
    logits, replica_logits = _data_parallel_logits(gathered, head, kind, degree)

    # Each entry keeps its source alive: a freed temporary's id could
    # otherwise be reused by a later tap and return the wrong rows.
    last_rows: dict[int, tuple[Tensor, Tensor]] = {}
    whole_batch: dict[int, tuple[Tensor, Tensor]] = {}

    def first_shard_everywhere(tensor: Tensor) -> Tensor:
        return _first_shard(everywhere(tensor))

    def last_token_rows(tensor: Tensor, _offsets: Tensor) -> Tensor:
        # A LAST step already gathered the final hidden rows for the logits.
        if kind is LogitRows.LAST and tensor is h:
            return gathered
        assert last_frames is not None
        if id(tensor) not in last_rows:
            last_rows[id(tensor)] = (
                tensor,
                gather_per_shard(tensor, last_frames, degree=degree),
            )
        return last_rows[id(tensor)][1]

    def everywhere(rows: Tensor) -> Tensor:
        # One allgather per distinct tap, whichever way the tap is read.
        if id(rows) not in whole_batch:
            whole_batch[id(rows)] = (rows, gather_replica_rows(rows))
        return whole_batch[id(rows)][1]

    hidden_states = tap_outputs(
        None,
        specs,
        captures,
        input_row_offsets,
        tap_norm,
        last_token_rows=last_token_rows,
        join=first_shard_everywhere,
        join_per_device_last=everywhere,
    )
    return TailOutputs(logits, hidden_states, tuple(state), replica_logits)
