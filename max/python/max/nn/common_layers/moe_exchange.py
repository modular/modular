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
"""Moves a decoder's rows to where its feed-forward block needs them.

Attention leaves the hidden states either replicated on every device (tensor
parallelism) or as each replica's own rows (data parallelism). A feed-forward
block either runs per row, as a dense MLP, a replicated expert set and the
peer-to-peer expert exchange do, or it sums every device's partial result for
the same rows, as tensor-parallel experts and the all-reduce expert exchange
do. :func:`moe_forward` picks the data movement between the two from the
tensor's mapping, so a decoder layer needs no case per layout.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from max import functional as F
from max.nn import Module
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Partial, Replicated, Sharded
from max.tensor.sharding.action import PerShard

__all__ = ["SumsOverDevices", "moe_forward"]


@runtime_checkable
class SumsOverDevices(Protocol):
    """A feed-forward block whose devices may each hold a partial result.

    A block that doesn't implement this runs per row: it takes whichever rows
    a device holds and returns their complete outputs.
    """

    @property
    def needs_every_row(self) -> bool:
        """Whether every device must hold every row of the input."""
        ...

    def complete_rows(self, y: Tensor) -> Tensor:
        """Completes a forward result that the devices hold in parts.

        Args:
            y: What ``forward`` returned for rows replicated on the mesh.

        Returns:
            The complete output rows, replicated on the mesh.
        """
        ...


def _needs_every_row(mlp: Module[..., Tensor]) -> bool:
    return isinstance(mlp, SumsOverDevices) and mlp.needs_every_row


def _per_row_output(mlp: Module[..., Tensor], y: Tensor) -> Tensor:
    """Returns ``y``, or raises if a block that runs per row returned partials.

    A block that sums partial results over devices and does not declare it
    would otherwise pass its partials on as complete rows.
    """
    if any(isinstance(p, Partial) for p in y.placements):
        raise TypeError(
            f"{type(mlp).__name__} runs per row but returned partial sums: "
            "declare needs_every_row through SumsOverDevices."
        )
    return y


def _own_rows(y: Tensor, like: Tensor) -> Tensor:
    """Cuts each device's rows of ``like`` out of its copy of the gathered ``y``."""
    counts = [F.shape_to_tensor(shard.shape)[0] for shard in like.local_shards]
    row_dims = [shard.shape[0] for shard in like.local_shards]
    stops: list[Tensor] = []
    for count in counts:
        stops.append(count if not stops else stops[-1] + count)

    def cut(rows: Tensor, device: int) -> Tensor:
        start = stops[device - 1] if device else None
        return F.slice_tensor(
            rows, [(slice(start, stops[device]), row_dims[device]), ...]
        )

    return F.call_on_mesh(cut, like.mesh, out_specs=like.mapping)(
        y, PerShard(range(like.mesh.num_devices))
    )


def moe_forward(
    mlp: Module[..., Tensor],
    h: Tensor,
    *args: object,
    call: Callable[..., Tensor] | None = None,
    **kwargs: object,
) -> Tensor:
    """Runs a feed-forward block on ``h`` and returns its output placed as ``h``.

    The movement follows from how ``h`` lies on its mesh and from whether the
    block :class:`SumsOverDevices`:

    - Rows held per replica, a per-row block: the block runs on them as they
      are.
    - Rows held per replica, a summing block: the rows are all-gathered, the
      block runs on the whole batch, and each replica keeps its own rows of
      the completed output.
    - Replicated rows, a per-row block: each device runs an even share of the
      rows, and the outputs are gathered.
    - Replicated rows, a summing block: the block runs and completes its
      output.

    Args:
        mlp: The feed-forward block, dense or MoE.
        h: The normalized hidden states, ``(rows, hidden)``.
        *args: Passed to ``mlp`` after the hidden states.
        call: Runs in place of ``mlp``, for example its shared subgraph.
            Whether the block sums over devices is still read from ``mlp``.
        **kwargs: Passed to ``mlp``, for example an expert-parallel MoE's
            ``ep`` buffers.

    Returns:
        The block's output, with the mapping and shard shapes of ``h``.

    Raises:
        NotImplementedError: If the block sums over devices, or the rows have
            to move, on a mesh of more than one axis.
        TypeError: If a block that runs per row returns partial sums.
    """
    run = mlp if call is None else call
    mesh = h.mesh
    replicated = all(isinstance(p, Replicated) for p in h.mapping.placements)
    summing = _needs_every_row(mlp)

    if not replicated and not summing:
        return _per_row_output(mlp, run(h, *args, **kwargs))
    if len(mesh.axis_names) != 1:
        # TODO(MXSERV-1102): Move rows, and sum partials, over a (dp, tp)
        # mesh. A summing block's partials span every device there, and one
        # axis's collective would complete only part of them.
        raise NotImplementedError(
            "moe_forward completes partial sums and moves rows only on a "
            f"one-axis mesh; got axes {mesh.axis_names}."
        )
    if replicated and summing:
        assert isinstance(mlp, SumsOverDevices)
        return mlp.complete_rows(run(h, *args, **kwargs))

    if replicated:
        # A per-row block needs each row on one device only. Sharing the rows
        # out also keeps a device's expert dispatch under its cap.
        rows = h.shape[0]
        y = _per_row_output(
            mlp, run(h.to(DeviceMapping(mesh, (Sharded(0),))), *args, **kwargs)
        )
        # Gathering the shards back gives a row count the compiler cannot
        # prove equal to the input's; it is, by construction.
        return F.rebind(
            y.to(DeviceMapping.replicated(mesh)), [rows, y.shape[1]]
        )

    assert isinstance(mlp, SumsOverDevices)
    # TODO(MXSERV-1102): A reduce-scatter over uneven replica rows would move
    # half the bytes of the all-gather, all-reduce and cut.
    gathered = F.allgather(h, tensor_axis=0, mesh_axis=0)
    y = mlp.complete_rows(run(gathered, *args, **kwargs))
    return _own_rows(y, h)
