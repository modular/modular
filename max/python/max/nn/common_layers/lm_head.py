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

"""LM head logits for data-parallel replicas from a vocabulary-split head."""

from __future__ import annotations

from collections.abc import Callable

from max import functional as F
from max.dtype import DType
from max.nn._graph_ops import sampling
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Replicated, Sharded

__all__ = [
    "gather_replica_rows",
    "mask_padded_tail",
    "masked_logits",
    "replica_logits",
    "replica_scorer",
    "vocab_parallel_logits",
]


def gather_replica_rows(rows: Tensor) -> Tensor:
    """Gathers every replica's rows onto every device, in replica order.

    A vocabulary-sharded head needs every replica's rows on every device.
    The replicas may hold different row counts. A replica of several devices
    first splits its rows among them, with no communication, so one
    all-gather over every device joins each row once.

    Args:
        rows: Each replica's own rows, split over the leading ``dp`` axis and
            whole across each replica's devices.

    Returns:
        The rows of the whole batch, replicated over every device.
    """
    mesh = rows.mesh
    every_device = DeviceMapping(mesh, (Sharded(0),) * mesh.ndim)
    return F.allgather(rows.to(every_device), mesh_axis=tuple(range(mesh.ndim)))


def vocab_parallel_logits(rows: Tensor, weight: Tensor) -> list[Tensor]:
    """Returns each replica's ``rows`` scored over the whole vocabulary.

    Each data-parallel replica keeps its rows on its own devices, and
    ``weight`` splits the LM head's vocabulary over every device of the
    mesh. :func:`gather_replica_rows` joins every replica's rows on every
    device, each row once. Every device then scores every row against its
    slice of the vocabulary, and one all-to-all hands each replica's first
    device its own rows over every slice. No device holds the whole head, and
    each replica receives only the logits of its own rows, however unevenly
    the replicas split the batch.

    Args:
        rows: ``[rows, hidden]``, split along axis 0 over the replicas' mesh
            axes, which lead the mesh, and whole across each replica's
            devices.
        weight: The ``[vocab, hidden]`` head, split along axis 0 over every
            device of the same mesh.

    Returns:
        One ``[replica rows, vocab]`` tensor per replica, in the head's
        dtype, on the replica's first device.

    Raises:
        ValueError: If ``rows`` is not split by replica over the leading
            mesh axes, or ``weight`` is not split over every device.
    """
    mesh = rows.mesh
    if mesh.num_devices == 1:
        return [rows @ weight.T]
    placements = rows.placements
    replica_axes = 0
    while replica_axes < len(placements) and _splits_rows(rows, replica_axes):
        replica_axes += 1
    if replica_axes == 0 or not all(
        isinstance(placement, Replicated)
        for placement in placements[replica_axes:]
    ):
        raise ValueError(
            "vocab_parallel_logits needs rows split by replica over the"
            f" leading mesh axes, got rows placed {rows.mapping}"
        )
    if not all(_splits_rows(weight, axis) for axis in range(mesh.ndim)):
        raise ValueError(
            "vocab_parallel_logits needs the head split over every device,"
            f" got it placed {weight.mapping}"
        )
    every_axis = tuple(range(mesh.ndim))
    logits = gather_replica_rows(rows) @ weight.T
    per_replica = mesh.num_devices // mesh.axis_size(range(replica_axes))
    sizes = [
        shard.shape[0] if device % per_replica == 0 else 0
        for device, shard in enumerate(rows.local_shards)
    ]
    shards = F.all_to_all(
        logits,
        split_axis=0,
        concat_axis=-1,
        mesh_axis=every_axis,
        split_sizes=sizes,
    ).local_shards
    return list(shards[::per_replica])


def replica_logits(
    rows: Tensor,
    weight: Tensor,
    unpadded_vocab_size: int | None = None,
    dtype: DType | None = None,
) -> list[Tensor]:
    """Returns each replica's sampling logits of its ``rows``.

    These are :func:`vocab_parallel_logits`'s logits, in ``dtype`` when
    given, with the head rows at or past ``unpadded_vocab_size`` masked
    (:func:`mask_padded_tail`).

    Args:
        rows: As :func:`vocab_parallel_logits` takes them, after the final
            norm.
        weight: As :func:`vocab_parallel_logits` takes it.
        unpadded_vocab_size: The tokenizer's vocabulary, when the head pads
            past it.
        dtype: The dtype to convert the logits to. ``None`` keeps the
            projection's dtype.

    Returns:
        One ``[replica rows, vocab]`` tensor per replica, on the replica's
        first device.
    """
    vocab_size = int(weight.shape[0])
    return [
        masked_logits(logits, vocab_size, unpadded_vocab_size, dtype)
        for logits in vocab_parallel_logits(rows, weight)
    ]


def replica_scorer(
    weight: Tensor,
    norm: Callable[[Tensor], Tensor] | None = None,
    unpadded_vocab_size: int | None = None,
    dtype: DType | None = None,
) -> Callable[[Tensor], list[Tensor]]:
    """Returns a function that scores each replica's rows with ``weight``.

    Args:
        weight: As :func:`vocab_parallel_logits` takes it.
        norm: The final norm to run on the rows first, or ``None`` when they
            are already normed.
        unpadded_vocab_size: The tokenizer's vocabulary, when the head pads
            past it.
        dtype: As :func:`replica_logits` takes it.

    Returns:
        A function from a replica-split rows tensor to each replica's
        masked logits, as :func:`replica_logits` returns them.
    """

    def score(rows: Tensor) -> list[Tensor]:
        return replica_logits(
            rows if norm is None else norm(rows),
            weight,
            unpadded_vocab_size,
            dtype,
        )

    return score


def mask_padded_tail(
    logits: Tensor, vocab_size: int, unpadded_vocab_size: int | None
) -> Tensor:
    """Sends the padding rows of a padded vocabulary to negative infinity.

    A head padded past its tokenizer has live weights in those rows, so a
    sampler could pick a token id no tokenizer decodes. The graph API's
    mask does the work, so both APIs mask the same ids.
    """
    return F.functional(sampling.mask_padded_tail)(
        logits, vocab_size, unpadded_vocab_size
    )


def masked_logits(
    logits: Tensor,
    vocab_size: int,
    unpadded_vocab_size: int | None,
    dtype: DType | None = None,
) -> Tensor:
    """Returns complete ``logits`` with the padding masked.

    The one place a head masks the ids its tokenizer doesn't decode, once
    the vocabulary shards are gathered. ``dtype`` converts the logits first;
    ``None`` keeps the projection's dtype, which the samplers read.
    """
    if dtype is not None:
        logits = logits.cast(dtype)
    return mask_padded_tail(logits, vocab_size, unpadded_vocab_size)


def _splits_rows(t: Tensor, mesh_axis: int) -> bool:
    """Whether ``t`` splits its axis 0 over ``mesh_axis``."""
    placement = t.placements[mesh_axis]
    return isinstance(placement, Sharded) and placement.axis % t.rank == 0
