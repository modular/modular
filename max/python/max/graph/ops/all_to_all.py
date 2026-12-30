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
"""Op implementation for all_to_all."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from max._core.dialects import mo
from max._core.dialects.builtin import IntegerAttr, IntegerType

from ..dim import Dim, DimLike, StaticDim
from ..graph import Graph
from ..type import _ChainType
from ..value import BufferValueLike, TensorType, TensorValue, TensorValueLike
from .utils import _buffer_values, _tensor_values


def check_split_sizes(
    sizes: Sequence[Dim], split: Dim, split_axis: int
) -> None:
    """Checks that one group's chunk sizes tile its inputs' split axis.

    Only static values are checked: a negative size, or static sizes that do
    not sum to a static ``split``.

    Args:
        sizes: The size of each chunk of the group, in rank order.
        split: The size of the group's inputs along ``split_axis``.
        split_axis: The axis the inputs split along, for the message.

    Raises:
        ValueError: If the sizes cannot tile the axis.
    """
    static = [int(s) for s in sizes if isinstance(s, StaticDim)]
    if any(s < 0 for s in static) or (
        isinstance(split, StaticDim)
        and len(static) == len(sizes)
        and sum(static) != int(split)
    ):
        raise ValueError(
            f"all_to_all split sizes {[str(s) for s in sizes]} do not "
            f"tile axis {split_axis} of size {split}"
        )


def all_to_all(
    inputs: Iterable[TensorValueLike],
    signal_buffers: Iterable[BufferValueLike],
    split_axis: int = 0,
    concat_axis: int = 0,
    group_size: int | None = None,
    split_sizes: Sequence[DimLike] | None = None,
) -> list[TensorValue]:
    """Collective all-to-all: each device sends one chunk to every peer.

    Each device splits its input into ``group_size`` chunks along
    ``split_axis`` and sends chunk ``j`` to rank ``j`` of its group. Each
    device's output concatenates the chunks it receives, in source rank
    order, along ``concat_axis``. With both axes ``0`` this is
    ``torch.distributed.all_to_all_single``; with different axes it moves a
    tensor sharded along ``concat_axis`` to one sharded along
    ``split_axis``. It is one launch: every device reads its chunks from its
    peers' inputs directly.

    The chunks are equal unless ``split_sizes`` gives their sizes. Every
    input of a group splits the same way, so each device receives one size
    of chunk from every peer. For example, logits that every device scores
    for the whole batch go back to the data-parallel replica that owns each
    row, however unevenly the replicas split the batch.

    Args:
        inputs: The input tensors, one per device. Shapes must match within
            a group.
        signal_buffers: Device buffer values used for synchronization.
        split_axis: The input axis split into one chunk per peer.
        concat_axis: The output axis the received chunks concatenate along.
        group_size: The number of contiguous devices per independent group.
            Defaults to all devices.
        split_sizes: The size along ``split_axis`` of the chunk each device
            receives, one per device. Within a group, the sizes must sum to
            the inputs' size along ``split_axis``. Defaults to equal chunks,
            which needs ``split_axis`` to divide by the group size.

    Returns:
        One output per device: its input's shape with ``split_axis`` set to
        the size of the chunk it receives and ``concat_axis`` multiplied by
        the group size.
    """
    inputs = _tensor_values(inputs)
    signal_buffers = _buffer_values(signal_buffers)
    num_devices = len(inputs)
    if num_devices == 0:
        raise ValueError("all_to_all requires at least one input")
    if len(signal_buffers) != num_devices:
        raise ValueError(
            f"expected number of inputs ({num_devices}) and number of "
            f"signal buffers ({len(signal_buffers)}) to match"
        )
    group_size = group_size or num_devices
    if group_size < 2 or num_devices % group_size != 0:
        raise ValueError(
            "all_to_all requires a group_size of at least 2 that evenly "
            f"divides the number of inputs. Got: {group_size=} and "
            f"{num_devices=}"
        )
    devices = [input.device for input in inputs]
    if len(set(devices)) < num_devices:
        raise ValueError(
            "all_to_all must have unique devices across its input tensors. "
            f"Got: {devices=}"
        )
    dtype = inputs[0].dtype
    rank = inputs[0].shape.rank
    if any(
        input.dtype != dtype or input.shape.rank != rank for input in inputs
    ):
        raise ValueError(
            "all_to_all must have the same dtype and rank across all input "
            f"tensors. Got: {inputs=}"
        )
    split_axis = split_axis + rank if split_axis < 0 else split_axis
    concat_axis = concat_axis + rank if concat_axis < 0 else concat_axis
    if not (0 <= split_axis < rank and 0 <= concat_axis < rank):
        raise ValueError(
            f"all_to_all axes ({split_axis}, {concat_axis}) are out of bounds "
            f"for rank {rank}"
        )
    for group_start in range(0, num_devices, group_size):
        group = inputs[group_start : group_start + group_size]
        if any(input.shape != group[0].shape for input in group[1:]):
            raise ValueError(
                "all_to_all must have the same shape across the inputs of "
                f"each group. Got: {inputs=}"
            )

    sizes: list[Dim]
    if split_sizes is None:
        sizes = []
        for input in inputs:
            split = input.shape[split_axis]
            if isinstance(split, StaticDim) and int(split) % group_size != 0:
                raise ValueError(
                    f"all_to_all cannot split axis {split_axis} of size "
                    f"{int(split)} into {group_size} chunks"
                )
            sizes.append(split // group_size)
    else:
        sizes = [Dim(size) for size in split_sizes]
        if len(sizes) != num_devices:
            raise ValueError(
                f"all_to_all needs one split size per input. Got "
                f"{len(sizes)} for {num_devices} inputs"
            )
        for group_start in range(0, num_devices, group_size):
            check_split_sizes(
                sizes[group_start : group_start + group_size],
                inputs[group_start].shape[split_axis],
                split_axis,
            )

    output_types = []
    for input, size in zip(inputs, sizes, strict=True):
        shape = list(input.shape)
        shape[split_axis] = size
        shape[concat_axis] = shape[concat_axis] * group_size
        output_types.append(
            TensorType(dtype=dtype, shape=shape, device=input.device)
        )

    graph = Graph.current
    in_chain = graph.device_chains.merge_for(devices)
    i64 = IntegerType(64)
    *results, out_chain = graph._add_op_generated(
        mo.DistributedAllToAllOp,
        output_types,
        _ChainType(),
        inputs,
        signal_buffers,
        in_chain,
        IntegerAttr(i64, split_axis),
        IntegerAttr(i64, concat_axis),
        IntegerAttr(i64, group_size),
    )
    graph._update_chain(out_chain)
    for device in devices:
        graph.device_chains[device] = out_chain
    return [res.tensor for res in results]
