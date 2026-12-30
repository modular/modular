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
"""Window-cache slots and attention lists of the DSpark draft blocks."""

from __future__ import annotations

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, Dim, DimLike, StaticDim, TensorValue, ops
from max.nn.kv_cache import PagedCacheValues

from .csa2 import leaf_slots


def host_scalar(value: DimLike) -> TensorValue:
    """``value`` as an int32 scalar on the host, as ``ops.range`` reads bounds.

    Only shapes: a symbolic dim is read off the shape and a static one is a
    constant. A bound held in a device tensor would be read back to the host
    every forward, which no device graph capture can record.
    """
    if isinstance(value, str):
        raise TypeError(f"a dim name ({value!r}) has no value; pass the count")
    if isinstance(value, StaticDim):
        value = value.dim
    elif isinstance(value, Dim):
        return ops.cast(TensorValue(value), DType.int32)
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"unsupported range bound {value!r}")
    return ops.constant(int(value), DType.int32, DeviceRef.CPU())


def arange_to(
    stop: DimLike, out_dim: DimLike, device: DeviceRef
) -> TensorValue:
    """``[0, stop)`` int32 on ``device`` with length ``out_dim``."""
    return ops.range(
        0,
        host_scalar(stop),
        1,
        out_dim=out_dim,
        device=device,
        dtype=DType.int32,
    )


def dspark_window_slots(
    cache: PagedCacheValues, starts: TensorValue, window: int, layer: int
) -> TensorValue:
    """Returns the window-cache slots of the context each block reads.

    Args:
        cache: The window cache leaf.
        starts: ``[b]`` int32, each request's first block position ``L_r``
            (one past its last committed token, whose context record is
            already stored).
        window: The sliding window length.
        layer: The stage's layer among the leaf's layers.

    Returns:
        ``[b, window]`` int32 slots; column ``w`` holds position
        ``L_r - window + w``, ``-1`` where that is negative.
    """
    device = starts.device
    b = starts.shape[0]
    back = ops.range(-window, 0, dtype=DType.int32, device=device)
    positions = ops.unsqueeze(
        ops.cast(starts, DType.int32), -1
    ) + ops.unsqueeze(back, 0)
    return leaf_slots(
        cache, ops.unsqueeze(arange_to(b, b, device), -1), positions, layer
    )


def dspark_block_index_lists(
    window_slots: TensorValue, block_slots: TensorValue, width: int
) -> TensorValue:
    """Builds each block query's attention list of window-cache slots.

    Every block query names its request's context slots, then every slot of
    its own block (the block is non-causal), then ``-1`` up to ``width``.

    Args:
        window_slots: ``[b, window]`` int32 context slots, ``-1`` for none.
        block_slots: ``[b, k]`` int32 slots of the block's rows.
        width: The list width, at least ``window + k``.

    Returns:
        ``[b * k, width]`` int32, request major.
    """
    b, window = window_slots.shape[0], int(window_slots.shape[1])
    k = int(block_slots.shape[1])
    lists = ops.concat(
        [
            ops.broadcast_to(ops.unsqueeze(window_slots, 1), [b, k, window]),
            ops.broadcast_to(ops.unsqueeze(block_slots, 1), [b, k, k]),
            ops.broadcast_to(
                ops.constant(-1, DType.int32, window_slots.device),
                [b, k, width - window - k],
            ),
        ],
        axis=-1,
    )
    return ops.reshape(lists, [b * k, width])
