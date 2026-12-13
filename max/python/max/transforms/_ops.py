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

"""Defines the ops that the transforms add to those of ``max.functional``.

:func:`stop_gradient` is public. ``slice_scatter`` is the adjoint of a
slice, which the vjp rule of indexing needs. Every transform registers its
own rules for both.
"""

from __future__ import annotations

from typing import Any

from max import functional as F
from max.functional.dispatch import _op
from max.graph import TensorValue, ops
from max.graph.ops.slice_tensor import expand_ellipsis
from max.tensor.sharding.action import replicated_rows
from max.tensor.tensor import Tensor


@_op
def stop_gradient(x: Tensor) -> Tensor:
    """Returns ``x`` unchanged, as a constant to differentiation.

    Its value is ``x``, and its derivative is zero: under :func:`grad` and
    :func:`vjp`, at every nesting depth, no derivative flows through it.

    .. code-block:: python

        from max import functional as F
        from max.transforms import grad, stop_gradient
        from max.tensor import Tensor

        x = Tensor([3.0])
        grad(lambda x: F.sum(x * x, axis=None))(x)  # 2 * x = [6]
        grad(lambda x: F.sum(x * stop_gradient(x), axis=None))(x)  # x = [3]

    Args:
        x: The tensor to treat as a constant.

    Returns:
        The values of ``x``.
    """
    return x


def _slice_scatter_graph(
    like: TensorValue, value: TensorValue, indices: Any
) -> TensorValue:
    """Returns zeros shaped like ``like``, with ``value`` at ``indices``."""
    zero = ops.broadcast_to(
        ops.constant(0, like.dtype, device=like.device), like.shape
    )
    buffer = ops.buffer_create(zero.type.as_buffer())
    buffer[...] = zero
    entries = expand_ellipsis(
        list(indices) if isinstance(indices, (list, tuple)) else [indices],
        like.rank,
    )
    axis, kept = 0, []
    for entry in entries:
        if entry is None:
            value = ops.squeeze(value, axis)
            continue
        kept.append(entry)
        if not isinstance(entry, (int, TensorValue)):
            axis += 1
    buffer[kept] = value
    return buffer[...]


# It runs on whole tensors: its indices are global.
slice_scatter = F.functional(
    _slice_scatter_graph,
    rule=lambda like, value, indices: replicated_rows(like, value),
)
