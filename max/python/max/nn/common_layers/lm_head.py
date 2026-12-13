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

from max import functional as F
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Replicated, Sharded


def vocab_parallel_logits(rows: Tensor, weight: Tensor) -> list[Tensor]:
    """Returns each replica's ``rows`` scored over the whole vocabulary.

    Each data-parallel replica keeps its rows on its own devices, and
    ``weight`` splits the LM head's vocabulary over every device of the
    mesh. A replica's devices first split its rows among themselves, with no
    communication, so one all-gather over every device joins each row once.
    Every device then scores every row against its slice of the vocabulary,
    and one all-to-all hands each replica's first device its own rows over
    every slice. No device holds the whole head, and each replica receives
    only the logits of its own rows, however unevenly the replicas split the
    batch.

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
    every_device = DeviceMapping(mesh, (Sharded(0),) * mesh.ndim)
    logits = (
        F.allgather(rows.to(every_device), tensor_axis=0, mesh_axis=every_axis)
        @ weight.T
    )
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


def _splits_rows(t: Tensor, mesh_axis: int) -> bool:
    """Whether ``t`` splits its axis 0 over ``mesh_axis``."""
    placement = t.placements[mesh_axis]
    return isinstance(placement, Sharded) and placement.axis % t.rank == 0
