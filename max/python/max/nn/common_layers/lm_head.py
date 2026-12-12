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
from max.tensor.sharding import Sharded


def vocab_parallel_logits(rows: Tensor, weight: Tensor) -> Tensor:
    """Returns each replica's ``rows`` scored over the whole vocabulary.

    Each data-parallel replica keeps its rows on its own device, and
    ``weight`` splits the LM head's vocabulary over the same devices. Every
    device scores every replica's rows against its slice of the vocabulary,
    then one all-to-all gives each replica its own rows over every slice. No
    device holds the whole head, and each receives only the logits of its
    own rows, however unevenly the replicas split the batch.

    Args:
        rows: ``[rows, hidden]``, split along axis 0 by replica, with one
            replica per device.
        weight: The ``[vocab, hidden]`` head, split along axis 0 over the
            same devices.

    Returns:
        The ``[rows, vocab]`` logits in the head's dtype, split like
        ``rows``.

    Raises:
        ValueError: If a replica's rows span more than one device, or the
            head is not split by vocabulary over the replicas.
    """
    mesh = rows.mesh
    # One device holds the only replica, and a tensor on it has no mesh axis
    # for the exchange to run over.
    if mesh.num_devices == 1:
        return rows @ weight.T
    axes = [
        axis
        for axis, placement in enumerate(rows.placements)
        if isinstance(placement, Sharded) and placement.axis % rows.rank == 0
    ]
    if mesh.axis_size(axes) != mesh.num_devices:
        raise ValueError(
            "vocab_parallel_logits needs one replica per device, got rows "
            f"placed {rows.mapping}"
        )
    if not all(
        isinstance(placement := weight.placements[axis], Sharded)
        and placement.axis % weight.rank == 0
        for axis in axes
        if mesh.mesh_shape[axis] > 1
    ):
        raise ValueError(
            "vocab_parallel_logits needs the head split by vocabulary over "
            f"the rows' replicas, got the head placed {weight.mapping}"
        )
    logits = F.allgather(rows, tensor_axis=0, mesh_axis=axes) @ weight.T
    return F.all_to_all(
        logits,
        split_axis=0,
        concat_axis=-1,
        mesh_axis=axes,
        split_sizes=[shard.shape[0] for shard in rows.local_shards],
    )
