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
"""What a decoder needs to run one attention replica per device.

Under data parallelism the batch arrives replicated, each replica cuts its
own requests' rows out after the embedding, the layers run on those rows, and
the replicas' last rows are gathered again for the head. These helpers are
that plumbing, so a decoder need not write its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from max import functional as F
from max.driver import CPU
from max.nn.common_layers.mesh_axis import DP
from max.nn.ep_config import EPConfig
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
    Unknown,
)

from .utils import split_replicated_batch

__all__ = [
    "DataParallelBatch",
    "check_data_parallel_experts",
    "gather_last_tokens",
    "is_data_parallel",
    "replica_context_lengths",
    "replica_mapping",
    "replica_rows_mapping",
    "split_replicas",
]


def check_data_parallel_experts(
    data_parallel_degree: int, ep: EPConfig | None
) -> None:
    """Raises if data-parallel attention runs an expert layout not validated.

    Under data parallelism the all-reduce expert exchange needs every
    replica's rows on every device. The shared feed-forward entry point
    gathers them, but no GPU run has shown it matches the tensor-parallel
    tokens yet, and the exchange's buffers are sized for one replica's rows.

    Args:
        data_parallel_degree: The number of attention replicas.
        ep: The expert-parallel exchange, or ``None`` without one.

    Raises:
        NotImplementedError: If more than one replica runs the all-reduce
            expert exchange.
    """
    # TODO(MXSERV-1102): Accept it once the exchange is sized for the
    # gathered rows and a GPU run matches the tensor-parallel tokens.
    if data_parallel_degree > 1 and ep is not None and ep.use_allreduce:
        raise NotImplementedError(
            f"data_parallel_degree={data_parallel_degree} with the allreduce "
            "expert exchange (ep_use_allreduce) is not supported yet. Turn "
            "off ep_use_allreduce."
        )


def is_data_parallel(mesh: DeviceMesh) -> bool:
    """Returns whether ``mesh`` runs one attention replica per device."""
    return DP in mesh.axis_names


def replica_context_lengths(
    batch_context_lengths: Sequence[Tensor], mesh: DeviceMesh
) -> Tensor:
    """Places the host context lengths on a host mirror of ``mesh``.

    The lengths come one per replica, or, on a ``(dp, tp)`` mesh, one per
    device, each holding its replica's (as the decoder's
    ``batch_context_lengths`` input types declare them). Of ``count``
    lengths, device ``i`` reads entry ``i // (mesh.num_devices // count)``.
    The host mesh has ``mesh``'s shape and axis names, so the attention
    layers address it like their device mesh.
    """
    count = len(batch_context_lengths)
    if mesh.num_devices % count:
        raise ValueError(
            f"{count} context lengths do not split the "
            f"{mesh.num_devices} devices of {mesh}"
        )
    group = mesh.num_devices // count
    cpu_mesh = DeviceMesh(
        tuple(CPU() for _ in range(mesh.num_devices)),
        mesh.mesh_shape,
        mesh.axis_names,
    )
    return Tensor.from_shard_values(
        [batch_context_lengths[i // group] for i in range(mesh.num_devices)],
        DeviceMapping(cpu_mesh, (Replicated(),) * mesh.ndim),
    )


def replica_mapping(mesh: DeviceMesh) -> DeviceMapping:
    """Returns the mapping of per-request device state on ``mesh``.

    Data-parallel replicas serve different requests, so their caches, state
    pools and row tables vary by device; tensor-parallel devices all hold
    the same rows.
    """
    return DeviceMapping(
        mesh,
        tuple(
            Unknown() if name == DP else Replicated()
            for name in mesh.axis_names
        ),
    )


def replica_rows_mapping(mesh: DeviceMesh) -> DeviceMapping:
    """Returns the mapping of rows split by replica.

    The rows are sharded over ``dp`` and replicated over any other axis.
    """
    return DeviceMapping(
        mesh,
        tuple(
            Sharded(0) if name == DP else Replicated()
            for name in mesh.axis_names
        ),
    )


@dataclass(frozen=True)
class DataParallelBatch:
    """The inputs that split a batch into its data-parallel replicas."""

    host_input_row_offsets: Tensor
    """The batch's row offsets, int64, on the host."""
    splits: Tensor
    """The first request of each replica, then the batch size, on the host."""


def split_replicas(
    h: Tensor,
    input_row_offsets: Tensor,
    batch: DataParallelBatch,
    group_size: int = 1,
) -> tuple[Tensor, Tensor]:
    """Cuts each replica's rows out of a replicated ragged batch.

    Args:
        h: The hidden states of the whole batch, replicated on every device.
        input_row_offsets: The batch's row offsets, replicated likewise.
        batch: The inputs that say which requests each replica serves.
        group_size: Devices per replica.

    Returns:
        Each replica's rows of ``h``, and their row offsets starting from
        zero.

    Raises:
        ValueError: If ``group_size`` doesn't evenly divide the devices.
    """
    return split_replicated_batch(
        h,
        input_row_offsets,
        batch.host_input_row_offsets,
        batch.splits,
        replica_rows_mapping(h.mesh),
        group_size=group_size,
    )


def _last_tokens(
    h: Tensor,
    input_row_offsets: Tensor,
    live_ends: Tensor | None,
) -> Tensor:
    ends = input_row_offsets[1:] if live_ends is None else live_ends
    return F.gather(h, ends - 1, axis=0)


def gather_last_tokens(
    h: Tensor,
    input_row_offsets: Tensor,
    live_ends: Tensor | None = None,
) -> Tensor:
    """Gathers the last token of each request from the ragged batch, per shard.

    Under data parallelism ``input_row_offsets`` is rebased into each replica's
    local frame, so its values only address that replica's own rows; the gather
    runs on each device's own rows, never through the auto-sharded
    ``F.gather``.

    Args:
        h: The hidden states, ``(rows, hidden)``.
        input_row_offsets: The row offsets of the requests in ``h``.
        live_ends: Each row's last live row in the same frame, when a
            merge parks filler behind a row's live end.

    Returns:
        One row per request, placed as ``h`` is.
    """
    if not h.is_distributed:
        return _last_tokens(h, input_row_offsets, live_ends)
    return F.call_on_mesh(_last_tokens, h.mesh, out_specs=h.mapping)(
        h, input_row_offsets, live_ends
    )
