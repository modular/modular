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
"""State a request keeps from one step to its next, beside its KV cache.

The serving engine that runs an exported graph owns the memory: a pool per
state, with a row for each request it seats. A step reads and writes the rows
of its requests in place, so no state moves between steps. The engine zeroes a
request's row before the request's first step, then writes what the host builds
of the state. A value that stays the same for a request's life, such as a key it
sent, is state too.

To add a state, name it and the shape of its row where the graph declares its
:class:`RequestPools`, and take its pools from the group where the graph uses
them. The engine needs no change: it reads only a pool's device and shape.

MAX Serve has no such pools. There, a
:class:`~max.pipelines.lib.request_state.RequestStateStore` holds a decoder's
state and prepares the graph's inputs from it each step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    DimLike,
    StaticDim,
    TensorType,
    TensorValue,
    Value,
    ops,
)
from typing_extensions import TypeVar

from ._graph_group import GraphGroup

__all__ = [
    "REQUEST_POOL_ROWS",
    "PoolRows",
    "RequestPool",
    "RequestPools",
    "RequestRow",
]

REQUEST_POOL_ROWS = "request_pool_rows"
"""The symbolic row count of every pool: a row for each request the engine
seats, after row 0, which padding rows share."""

_LeafT = TypeVar("_LeafT", default=Value[Any])


@dataclass(frozen=True)
class RequestRow:
    """One request's row of a state."""

    dtype: DType
    shape: tuple[int, ...]
    every_device: bool = False
    """Whether each device of a data-parallel replica keeps a pool, in place
    of the replica's first device alone."""


@dataclass(frozen=True)
class PoolRows:
    """Rows of a pool that a kernel reads or writes in place.

    A pool whose rows hold ``K`` entries, ``[pool_rows, K, ...]``, is
    ``[pool_rows * K, ...]`` to a kernel, and ``rows`` names rows of that view.
    A kernel that reads takes a negative row for no entry. A kernel that writes
    takes none.
    """

    pool: BufferValue
    rows: TensorValue


@dataclass(frozen=True)
class RequestPool:
    """A pool of one state, and the rows of it that a step uses."""

    buffer: BufferValue
    """The state, ``[pool_rows, *row]``."""
    rows: TensorValue
    """The pool row of each step row's request, ``[rows]`` int64."""

    def entry(self, index: int) -> PoolRows:
        """Returns entry ``index`` of each step row's ``K``, ``[rows]``.

        Raises:
            ValueError: If a pool row holds no such entry.
        """
        width = int(self.buffer.shape[1])
        if not 0 <= index < width:
            raise ValueError(f"a pool row holds {width} entries, not {index}")
        return PoolRows(self.buffer, self.rows * width + index)

    def entries(self, count: DimLike) -> PoolRows:
        """Returns the first ``count`` of each step row's ``K`` entries.

        Args:
            count: The entries to take. The caller keeps a symbolic count
                within ``K``.

        Returns:
            The pool rows, ``[rows, count]``.

        Raises:
            ValueError: If ``count`` is static and a pool row holds fewer.
        """
        width = int(self.buffer.shape[1])
        count = Dim(count)
        if isinstance(count, StaticDim) and int(count) > width:
            raise ValueError(f"a pool row holds {width} entries, not {count}")
        index = ops.range(
            0,
            count,
            1,
            out_dim=count,
            device=self.rows.device,
            dtype=DType.int64,
        )
        return PoolRows(
            self.buffer,
            ops.unsqueeze(self.rows, 1) * width + ops.unsqueeze(index, 0),
        )


class RequestPools(GraphGroup[str, tuple[_LeafT, ...]]):
    """The states a graph keeps for its requests in the engine's pools.

    ``rows`` holds a tensor per data-parallel replica, on the replica's first
    device: the pool row of each of its step rows, ``[rows]`` uint32. A request
    has the same row in every pool of its replica. Each other field is a
    state's pools, of any name.
    """

    kind = "request_pools"

    @staticmethod
    def declare(
        states: Mapping[str, RequestRow],
        replicas: Sequence[Sequence[DeviceRef]],
        rows: Sequence[DimLike],
    ) -> RequestPools[TensorType | BufferType]:
        """Returns the group a graph takes to keep ``states``.

        Args:
            states: Each state's row, by the state's name.
            replicas: Each data-parallel replica's devices.
            rows: Each replica's count of step rows.
        """
        # As keywords, so a state named ``rows`` raises.
        return RequestPools(
            rows=tuple(
                TensorType(DType.uint32, [count], devices[0])
                for devices, count in zip(replicas, rows, strict=True)
            ),
            **{
                name: tuple(
                    BufferType(
                        row.dtype, [REQUEST_POOL_ROWS, *row.shape], device
                    )
                    for devices in replicas
                    for device in (devices if row.every_device else devices[:1])
                )
                for name, row in states.items()
            },
        )

    def pools(self: RequestPools[Value[Any]], name: str) -> list[RequestPool]:
        """Returns the pools of state ``name``, in device order."""
        rows, pools = self["rows"], self[name]
        per_replica = len(pools) // len(rows)
        return [
            RequestPool(
                pool.buffer,
                rows[index // per_replica]
                .tensor.to(pool.buffer.device)
                .cast(DType.int64),
            )
            for index, pool in enumerate(pools)
        ]
