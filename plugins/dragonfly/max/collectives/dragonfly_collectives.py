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

A serving engine that runs no Python sets the group up with the
``collective_init`` graph (:class:`CollectiveInitGraph`, exported through
:func:`collective_init_spec`) instead. That graph also returns each device's
DATA, SIGNAL and TCM regions, which the engine binds as a decoder's
:class:`~max.nn.legacy.graph_groups.CollectiveRegions` inputs
(:func:`collective_region_types`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from max.driver import Buffer, Device, is_virtual_device_mode
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    Type,
    ops,
)
from max.graph import Module as GraphModule
from max.nn.legacy.graph_groups import CollectiveRegions
from max.pipelines.lib.graph_specs import GraphSpec

__all__ = [
    "REGION_WORDS",
    "CollectiveInitGraph",
    "EpRegions",
    "collective_init_spec",
    "collective_region_types",
    "collectives_setup_graph",
    "group_ranks",
    "setup_collectives",
]

REGION_WORDS = 6
"""Words in each device's ``collective_init`` output: the DATA, SIGNAL and TCM
address and size in bytes, in that order."""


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


def group_ranks(num_devices: int, group_size: int = 0) -> list[int]:
    """Returns each device's rank in its group, as the setup op reports it:
    device ``i`` is rank ``i % group_size``, or ``i`` with one group.

    Raises:
        ValueError: If a nonzero ``group_size`` is below 2 or does not divide
            ``num_devices``.
    """
    if group_size and (group_size < 2 or num_devices % group_size):
        raise ValueError(
            f"group_size {group_size} must be 0, or at least 2 and divide"
            f" the {num_devices} devices"
        )
    group = group_size or num_devices
    return [i % group for i in range(num_devices)]


def collectives_setup_graph(
    devices: Sequence[DeviceRef],
    ep: EpRegions | None = None,
    custom_extensions: Sequence[Path] = (),
    group_size: int = 0,
) -> Graph:
    """Builds the one-off graph that runs
    ``distributed.dragonfly.collectives.setup`` on ``devices``, in rank order.

    It takes one ``int32[1]`` input per device, of which only the placement is
    read: an op with no inputs would be folded into the model's init and
    cached. Each device's rank is a graph output, on the host, so the op is
    not dropped as dead code. ``custom_extensions`` names the kernel packages
    when the session does not load them already. A ``group_size`` below the
    device count sets up each contiguous run of that many devices as its own
    group, and each device's rank is its rank in its group.

    Raises:
        ValueError: If ``devices`` is empty, or ``group_size`` does not split
            them (:func:`group_ranks`).
    """
    if not devices:
        raise ValueError("collectives_setup_graph: devices is empty")
    group_ranks(len(devices), group_size)
    parameters: dict[str, int] = {}
    if ep is not None:
        parameters = {
            "hidden_size": ep.hidden_size,
            "top_k": ep.top_k,
            "n_experts": ep.n_experts,
            "max_tokens_per_rank": ep.max_tokens_per_rank,
            "ep_rows": ep.ep_rows,
        }
    if group_size:
        parameters["group_size"] = group_size
    with Graph(
        "dragonfly_collectives_setup",
        input_types=_placement_types(devices),
        custom_extensions=list(custom_extensions),
    ) as graph:
        ranks = _setup(
            devices, [value.tensor for value in graph.inputs], parameters
        )
        # A multi-device op's outputs on devices past the first read back the
        # first device's buffer, so each rank reaches the host in the graph.
        graph.output(*(rank.to(DeviceRef.CPU()) for rank in ranks))
    return graph


def _placement_types(devices: Sequence[DeviceRef]) -> list[TensorType]:
    return [TensorType(DType.int32, [1], device=device) for device in devices]


def _setup(
    devices: Sequence[DeviceRef],
    placement: Sequence[TensorValue],
    parameters: dict[str, int] | None = None,
) -> list[TensorValue]:
    """Runs ``distributed.dragonfly.collectives.setup`` and returns each
    device's rank, on that device."""
    ranks = ops.custom(
        "distributed.dragonfly.collectives.setup",
        device=devices[0],
        values=list(placement),
        out_types=_placement_types(devices),
        parameters=parameters or {},
    )
    return [rank.tensor for rank in ranks]


@dataclass(frozen=True)
class CollectiveInitGraph:
    """Builds the ``collective_init`` graph, as a pipeline's graph spec
    traces it.

    The graph sets up the qshmem group of ``devices`` with
    ``distributed.dragonfly.collectives.setup``, then looks up each device's
    regions with ``distributed.dragonfly.qshmem.regions``. The lookup takes
    the setup's per-device ranks as its placement inputs, so the data
    dependency orders the two ops and keeps the setup alive.

    A raw graph, because the serving engine runs it as is. It takes one
    ``int32[1]`` per device, in rank order, of which only the placement is
    read (an op with no inputs would be folded into model init). It returns
    one ``int64[6]`` per device on the host, in rank order, laid out as
    :data:`REGION_WORDS` describes. The setup keeps a group that exists, so
    running the graph again is safe. Where the setup builds no flat group of
    the contiguous devices (the collectives use QCCL or the two-level route,
    or the devices are spaced), every word is zero, and the collectives set
    themselves up when they first run.

    The graph's real effect is hidden: it creates the group as process-global
    state in the kernel library, which the decoder's host collectives then
    find by key. Its outputs describe that state but don't carry it, so the
    engine must run this graph before any graph with a collective on these
    devices.

    TODO(DRIV-814): Own the group in the driver plugin, so its lifetime and
    lookup are explicit.
    TODO(GEX-4723): Supply the regions from compiler-managed collective state,
    which replaces this graph.
    """

    devices: tuple[DeviceRef, ...]
    """The group's devices, in rank order."""

    def __post_init__(self) -> None:
        if len(self.devices) < 2:
            raise ValueError(
                "CollectiveInitGraph: a qshmem group needs two devices, got"
                f" {len(self.devices)}"
            )

    def input_types(self) -> list[TensorType]:
        """Returns the placement input types, one per device."""
        return _placement_types(self.devices)

    def trace(
        self,
        *input_types: Type[Any],
        name: str | None = None,
        module: GraphModule | None = None,
        custom_extensions: Iterable[Path] = (),
        is_device_graph: bool = False,
    ) -> Graph:
        """Traces the graph over ``input_types``, as :meth:`input_types`
        returns them. ``name`` defaults to ``"collective_init"``."""
        return Graph(
            "collective_init" if name is None else name,
            self._forward,
            input_types=input_types,
            custom_extensions=list(custom_extensions),
            module=module,
            is_device_graph=is_device_graph,
        )

    def state_dict(self) -> dict[str, Buffer]:
        """Returns no weights: the graph has none."""
        return {}

    def _forward(self, *placement: TensorValue) -> list[TensorValue]:
        ranks = _setup(self.devices, placement)
        regions = ops.custom(
            "distributed.dragonfly.qshmem.regions",
            device=self.devices[0],
            values=ranks,
            out_types=[
                TensorType(DType.int64, [REGION_WORDS], device=device)
                for device in self.devices
            ],
        )
        return [r.tensor.to(DeviceRef.CPU()) for r in regions]


def collective_init_spec(
    devices: Sequence[DeviceRef], custom_extensions: Sequence[Path] = ()
) -> GraphSpec | None:
    """Returns the ``collective_init`` graph spec a pipeline exports for a
    serving engine to run once at startup over ``devices``, or None for
    fewer than two devices, which run no collective.

    Every Dragonfly export whose decoder runs collectives across devices
    carries it, so the engine sets the group up before the decoder's first
    collective. The graph itself works out which group the collectives use
    on the serving host, so the export doesn't.
    """
    if len(devices) < 2:
        return None
    init = CollectiveInitGraph(tuple(devices))
    return GraphSpec(
        init,
        "collective_init",
        init.input_types(),
        custom_extensions=custom_extensions,
    )


def collective_region_types(
    devices: Sequence[DeviceRef],
) -> CollectiveRegions[BufferType]:
    """Returns the decoder input types of each device's regions, one
    ``uint8`` buffer per device and region.

    Each region's size is one symbolic dim shared by every device, since the
    serving engine binds the buffers at the sizes ``collective_init``
    reports.
    """
    return CollectiveRegions(
        {
            name: tuple(
                BufferType(
                    DType.uint8, [f"collective_regions_{name}_bytes"], device
                )
                for device in devices
            )
            for name in ("data", "signal", "tcm")
        }
    )


def setup_collectives(
    session: InferenceSession,
    devices: Sequence[Device],
    ep: EpRegions | None = None,
    custom_extensions: Sequence[Path] = (),
    group_size: int = 0,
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

    A ``group_size`` below the device count sets up each contiguous run of
    that many devices as its own group, each with the EP and SP regions, as
    data-parallel replicas of a tensor-parallel model use them.

    Does nothing for fewer than two devices, even with ``ep``, because the EP
    and SP collectives run only across two or more ranks. Also does nothing on
    virtual devices (a compile-only run has nothing to allocate on), or
    without ``ep`` when the all-reduce is forced onto QCCL.

    Raises:
        ValueError: If a nonzero ``group_size`` is below 2 or does not divide
            the device count, also on virtual devices.
        RuntimeError: If a device reports a rank other than its position.
            The setup graph also raises if ``ep`` is given and the runtime has
            no qshmem, or if ``devices`` are not contiguous.
    """
    expected = group_ranks(len(devices), group_size)
    if len(devices) < 2 or is_virtual_device_mode():
        return
    graph = collectives_setup_graph(
        [DeviceRef.from_device(device) for device in devices],
        ep,
        custom_extensions,
        group_size,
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
    if ranks != expected:
        raise RuntimeError(
            f"distributed.dragonfly.collectives.setup: devices report ranks"
            f" {ranks}"
        )
