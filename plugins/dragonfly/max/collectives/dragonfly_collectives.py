# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""The setup step a Dragonfly model runs before its graphs use a collective.

A qshmem group's communicator and regions come from collective calls that
every rank must make at once. ``setup_collectives`` makes them for all of a
model's devices from a one-off graph, so no collective inside a model graph
has to build its group.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from max.driver import Buffer, Device, is_virtual_device_mode
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

__all__ = ["EpRegions", "collectives_setup_graph", "setup_collectives"]


@dataclass(frozen=True)
class EpRegions:
    """The sizes of the expert- and sequence-parallel regions a group holds.

    The EP and SP collectives on a group need them, and a group's regions
    never grow, so set them up for the largest call.
    """

    hidden_size: int
    top_k: int
    n_experts: int
    max_tokens_per_rank: int
    ep_rows: int = 0
    """Rows per rank the EP areas hold; 0 means ``max_tokens_per_rank``."""


def collectives_setup_graph(
    devices: Sequence[DeviceRef],
    ep: EpRegions | None = None,
    custom_extensions: Sequence[Path] = (),
) -> Graph:
    """Builds the one-off graph that runs
    ``distributed.dragonfly.collectives.setup`` on ``devices``, in rank order.

    It takes one ``int32[1]`` input per device, of which only the placement is
    read: an op with no inputs would be folded into the model's init and
    cached. Each device's rank is a graph output, on the host, so the op is
    not dropped as dead code. ``custom_extensions`` names the kernel packages
    when the session does not load them already.

    Raises:
        ValueError: If ``devices`` is empty.
    """
    if not devices:
        raise ValueError("collectives_setup_graph: devices is empty")
    parameters: dict[str, int] = {}
    if ep is not None:
        parameters = {
            "hidden_size": ep.hidden_size,
            "top_k": ep.top_k,
            "n_experts": ep.n_experts,
            "max_tokens_per_rank": ep.max_tokens_per_rank,
            "ep_rows": ep.ep_rows,
        }
    with Graph(
        "dragonfly_collectives_setup",
        input_types=[
            TensorType(DType.int32, [1], device=device) for device in devices
        ],
        custom_extensions=list(custom_extensions),
    ) as graph:
        ranks = ops.custom(
            "distributed.dragonfly.collectives.setup",
            device=devices[0],
            values=[value.tensor for value in graph.inputs],
            out_types=[
                TensorType(DType.int32, [1], device=device)
                for device in devices
            ],
            parameters=parameters,
        )
        # A multi-device op's outputs on devices past the first read back the
        # first device's buffer, so each rank reaches the host in the graph.
        graph.output(*(rank.tensor.to(DeviceRef.CPU()) for rank in ranks))
    return graph


def setup_collectives(
    session: InferenceSession,
    devices: Sequence[Device],
    ep: EpRegions | None = None,
    custom_extensions: Sequence[Path] = (),
) -> None:
    """Sets up the collectives over ``devices``, in rank order, before any
    model graph runs a collective on them.

    Builds every qshmem group those collectives use, with the EP and SP
    regions when ``ep`` is given. A model's ``ep_init`` calls it.

    A group that already exists is kept, so a second call for the same
    devices is safe while collectives run, but it cannot add or grow regions.
    A call for other devices that share one of these at the same SIGNAL level
    (both contiguous or both evenly spaced) retires the group that held the
    level: that group raises from then on, and a collective it is running can
    hang.

    Does nothing for fewer than two devices, even with ``ep``, because the EP
    and SP collectives run only across two or more ranks. Also does nothing on
    virtual devices (a compile-only run has nothing to allocate on), or
    without ``ep`` when the all-reduce is forced onto QCCL.

    Raises:
        RuntimeError: If a device reports a rank other than its position.
            The setup graph also raises if ``ep`` is given and the runtime has
            no qshmem, or if ``devices`` are not contiguous.
    """
    if len(devices) < 2 or is_virtual_device_mode():
        return
    graph = collectives_setup_graph(
        [DeviceRef.from_device(device) for device in devices],
        ep,
        custom_extensions,
    )
    placement = [
        Buffer.from_numpy(np.full(1, -1, dtype=np.int32)).to(device)
        for device in devices
    ]
    results = session.load(graph).execute(*placement)
    ranks = []
    for result in results:
        assert isinstance(result, Buffer)
        ranks.append(int(result.to_numpy()[0]))
    if ranks != list(range(len(devices))):
        raise RuntimeError(
            f"distributed.dragonfly.collectives.setup: devices report ranks"
            f" {ranks}"
        )
