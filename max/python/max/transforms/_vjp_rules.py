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

"""Defines the vjp rule of each op.

A rule returns the cotangents of a call's arguments from the cotangent of
its result: the transpose of the op's Jacobian, applied to the cotangent.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from max import functional as F
from max.dtype import DType
from max.functional import spmd_ops
from max.graph import Shape
from max.tensor.sharding import DeviceMapping, Replicated, Sharded
from max.tensor.sharding.per_shard_dim import global_shape
from max.tensor.tensor import Tensor

from ._common import gather_elements, iota, is_float
from ._derivatives import (
    BINARY_DERIVATIVES,
    UNARY_DERIVATIVES,
    ZERO_DERIVATIVE_OPS,
    leave_one_out_product,
)
from ._ops import slice_scatter, stop_gradient
from ._vjp import cotangent_mapping, register_vjp


def sum_to(x: Tensor, shape: Shape) -> Tensor:
    """Sums ``x`` back to ``shape``, undoing broadcasting."""
    target = list(shape)
    while x.rank > len(target):
        x = F.squeeze(F.sum(x, axis=0), 0)
    for axis, (have, want) in enumerate(zip(x.shape, target, strict=True)):
        if want == 1 and have != 1:
            x = F.sum(x, axis=axis)
    return x


def _replicated(x: Tensor) -> Tensor:
    """Returns ``x`` with every device holding all of it.

    Slicing a split axis by global positions needs the whole tensor.
    """
    if not x.is_distributed:
        return x
    return F.transfer_to(
        x, DeviceMapping(x.mesh, (Replicated(),) * x.mesh.ndim)
    )


def _accumulation_dtype(dtype: DType) -> DType:
    """Returns the dtype in which to sum many cotangents into one element.

    With a ``p``-bit significand, adding a term smaller than ``2**-(p + 1)``
    times the sum leaves the sum unchanged: 1/512 of it in bf16.
    """
    return DType.float32 if dtype in (DType.bfloat16, DType.float16) else dtype


# Elementwise ops, from the tables.


def _unary_vjp(op: Callable[..., Any]) -> Callable[..., Any]:
    derivative = UNARY_DERIVATIVES[op]

    def rule(primals: Any, out: Any, cotangent: Any) -> Any:
        x, *rest = primals
        return (
            cotangent * derivative(x, out, *rest),
            *([None] * len(rest)),
        )

    return rule


for op in UNARY_DERIVATIVES:
    register_vjp(op, _unary_vjp(op))


def _binary_vjp(op: Callable[..., Any]) -> Callable[..., Any]:
    derivatives = BINARY_DERIVATIVES[op]

    def rule(primals: Any, out: Any, cotangent: Any) -> Any:
        lhs, rhs = primals
        return tuple(
            sum_to(cotangent * derivative(lhs, rhs, out), p.shape)
            if derivative is not None and is_float(p)
            else None
            for p, derivative in zip(primals, derivatives, strict=True)
        )

    return rule


for op in BINARY_DERIVATIVES:
    register_vjp(op, _binary_vjp(op))
for op in ZERO_DERIVATIVE_OPS:
    register_vjp(op, lambda primals, out, cotangent: None)


# Arithmetic.


def _add_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    lhs, rhs = primals
    return (
        sum_to(cotangent, lhs.shape) if is_float(lhs) else None,
        sum_to(cotangent, rhs.shape) if is_float(rhs) else None,
    )


register_vjp(F.add, _add_vjp)


def _sub_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    lhs, rhs = primals
    return (
        sum_to(cotangent, lhs.shape) if is_float(lhs) else None,
        sum_to(-cotangent, rhs.shape) if is_float(rhs) else None,
    )


register_vjp(F.sub, _sub_vjp)
register_vjp(F.negate, lambda primals, out, cotangent: (-cotangent,))
register_vjp(
    F.cast,
    lambda primals, out, cotangent: (
        F.cast(cotangent, primals[0].dtype) if is_float(primals[0]) else None,
        None,
    ),
)


def _where_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    condition, x, y = primals
    zero = F.zeros_like(cotangent)
    return (
        None,
        sum_to(F.where(condition, cotangent, zero), x.shape)
        if is_float(x)
        else None,
        sum_to(F.where(condition, zero, cotangent), y.shape)
        if is_float(y)
        else None,
    )


register_vjp(F.where, _where_vjp)


# The matrix product.


def _matmul_vjp(primals: Any, out: Any, cotangent: Any, **params: Any) -> Any:
    lhs, rhs = primals
    # A vector operand is a one-row (lhs) or one-column (rhs) matrix, and
    # the result loses that axis.
    lhs_matrix = F.unsqueeze(lhs, 0) if lhs.rank == 1 else lhs
    rhs_matrix = F.unsqueeze(rhs, -1) if rhs.rank == 1 else rhs
    if rhs.rank == 1:
        cotangent = F.unsqueeze(cotangent, -1)
    if lhs.rank == 1:
        cotangent = F.unsqueeze(cotangent, -2)
    # The cotangent has the forward call's out_dtype, which may differ from
    # the operands' dtype. Each product accumulates in it.
    lhs_cot = sum_to(
        F.matmul(
            cotangent,
            F.transpose(rhs_matrix, -1, -2),
            out_dtype=cotangent.dtype,
        ),
        lhs_matrix.shape,
    )
    lhs_cot = F.cast(
        F.squeeze(lhs_cot, 0) if lhs.rank == 1 else lhs_cot, lhs.dtype
    )
    # The batch folded into rows makes the sum over it one 2-D product,
    # accumulated by the matmul rather than summed afterwards, unless that
    # would gather a split middle axis, as in sequence parallelism.
    fold_rows = rhs.rank == 2 < lhs.rank and all(
        p.axis in (0, t.rank - 1)
        for t in (lhs, cotangent)
        for p in t.placements
        if isinstance(p, Sharded)
    )
    if fold_rows:
        shape = global_shape(lhs.shape)
        rows = math.prod(shape[:-1])
        rhs_cot = F.cast(
            F.matmul(
                F.transpose(F.reshape(lhs, [rows, shape[-1]]), 0, 1),
                F.reshape(cotangent, [rows, global_shape(cotangent.shape)[-1]]),
                out_dtype=cotangent.dtype,
            ),
            rhs.dtype,
        )
    else:
        rhs_cot = sum_to(
            F.matmul(
                F.transpose(lhs_matrix, -1, -2),
                cotangent,
                out_dtype=cotangent.dtype,
            ),
            rhs_matrix.shape,
        )
        rhs_cot = F.cast(
            F.squeeze(rhs_cot, -1) if rhs.rank == 1 else rhs_cot, rhs.dtype
        )
    return lhs_cot, rhs_cot


register_vjp(F.matmul, _matmul_vjp)


# Reductions.


def _sum_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, _axis = primals
    shape = global_shape(x.shape)
    # A reduction of a scalar has one element, and a scalar has no axis to
    # broadcast along.
    if x.rank == 0:
        return F.reshape(cotangent, shape), None
    return F.broadcast_to(cotangent, shape), None


register_vjp(F.sum, _sum_vjp)


def _mean_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, axis = primals
    # The count is summed, since a symbolic size has no value to divide by.
    count = F.sum(F.ones_like(x), axis)
    return _sum_vjp(primals, out, cotangent / count)


register_vjp(F.mean, _mean_vjp)


def _reduce_extremum_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, axis = primals
    winners = F.cast(x == out, x.dtype)
    return winners * (cotangent / F.sum(winners, axis)), None


register_vjp(spmd_ops._max, _reduce_extremum_vjp)
register_vjp(spmd_ops._min, _reduce_extremum_vjp)
register_vjp(
    F.prod,
    lambda primals, out, cotangent: (
        cotangent * leave_one_out_product(*primals),
        None,
    ),
)
register_vjp(
    F.softmax,
    lambda primals, out, cotangent: (
        out * (cotangent - F.sum(cotangent * out, primals[1])),
        None,
    ),
)
register_vjp(
    F.logsoftmax,
    lambda primals, out, cotangent: (
        cotangent - F.exp(out) * F.sum(cotangent, primals[1]),
        None,
    ),
)
register_vjp(
    F.cumsum,
    lambda primals, out, cotangent: (
        F.cumsum(cotangent, primals[1], primals[2], not primals[3]),
        None,
        None,
        None,
    ),
)


# Shape.

# These ops are linear: the vjp of each is its adjoint.
register_vjp(
    F.reshape,
    lambda primals, out, cotangent: (
        F.reshape(cotangent, global_shape(primals[0].shape)),
        None,
    ),
)
register_vjp(
    F.rebind,
    lambda primals, out, cotangent: (
        F.rebind(cotangent, global_shape(primals[0].shape)),
        None,
        None,
        None,
    ),
)
register_vjp(
    F.flatten,
    lambda primals, out, cotangent: (
        F.reshape(cotangent, global_shape(primals[0].shape)),
        None,
        None,
    ),
)
register_vjp(
    F.broadcast_to,
    lambda primals, out, cotangent: (
        sum_to(cotangent, primals[0].shape),
        None,
    ),
)
register_vjp(
    F.transpose,
    lambda primals, out, cotangent: (
        F.transpose(cotangent, primals[1], primals[2]),
        None,
        None,
    ),
)


def _permute_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, dims = primals
    inverse = [0] * x.rank
    for i, d in enumerate(dims):
        inverse[d % x.rank] = i
    return F.permute(cotangent, inverse), None


register_vjp(F.permute, _permute_vjp)
register_vjp(
    F.squeeze,
    lambda primals, out, cotangent: (F.unsqueeze(cotangent, primals[1]), None),
)
register_vjp(
    F.unsqueeze,
    lambda primals, out, cotangent: (F.squeeze(cotangent, primals[1]), None),
)
register_vjp(
    F.band_part,
    lambda primals, out, cotangent: (
        F.band_part(cotangent, *primals[1:]),
        None,
        None,
        None,
    ),
)


def _tile_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, repeats = primals
    interleaved = [
        n
        for r, d in zip(repeats, global_shape(x.shape), strict=True)
        for n in (r, d)
    ]
    summed = F.reshape(cotangent, interleaved)
    for axis in range(0, len(interleaved), 2):
        summed = F.sum(summed, axis)
    return F.reshape(summed, global_shape(x.shape)), None


register_vjp(F.tile, _tile_vjp)


def _pad_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, paddings, mode, _value = primals
    if mode != "constant":
        raise NotImplementedError(f"vjp of pad with mode {mode!r}")
    # The adjoint of padding with a constant is the slice that drops it.
    cotangent = _replicated(cotangent)
    for axis in range(x.rank):
        before, after = paddings[2 * axis : 2 * axis + 2]
        if before or after:
            cotangent = cotangent[
                (*[slice(None)] * axis, slice(before, -after or None))
            ]
    return cotangent, None, None, None


register_vjp(F.pad, _pad_vjp)


def _repeat_interleave_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, repeats, axis, _out_dim = primals
    if not isinstance(repeats, int) or axis is None:
        raise NotImplementedError("vjp of repeat_interleave by a tensor")
    axis %= x.rank
    shape = global_shape(x.shape)
    grouped = F.reshape(
        cotangent, [*shape[:axis], shape[axis], repeats, *shape[axis + 1 :]]
    )
    return F.squeeze(F.sum(grouped, axis + 1), axis + 1), None, None, None


register_vjp(F.repeat_interleave, _repeat_interleave_vjp)


# Joining and splitting.


def _concat_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    values, axis = primals
    sizes = [global_shape(v.shape)[axis] for v in values]
    # One cotangent per value, in the container the values came in.
    return type(values)(F.split(cotangent, sizes, axis)), None


register_vjp(F.concat, _concat_vjp)


def _stack_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    values, axis, _device = primals
    parts = F.split(cotangent, [1] * len(values), axis)
    return type(values)(F.squeeze(p, axis) for p in parts), None, None


register_vjp(F.stack, _stack_vjp)


def _split_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    axis = primals[-1]
    return F.concat(list(cotangent), axis), *([None] * (len(primals) - 1))


register_vjp(F.split, _split_vjp)
register_vjp(F.chunk, _split_vjp)


# Indexing.

register_vjp(
    F.slice_tensor,
    lambda primals, out, cotangent: (
        slice_scatter(
            _replicated(primals[0]), _replicated(cotangent), primals[1]
        ),
        None,
    ),
)
register_vjp(
    slice_scatter,
    lambda primals, out, cotangent: (
        None,
        cotangent[
            tuple(primals[2]) if isinstance(primals[2], list) else primals[2]
        ],
        None,
    ),
)
register_vjp(
    spmd_ops._getitem,
    lambda primals, out, cotangent: (
        slice_scatter(
            primals[0],
            cotangent,
            tuple(primals[1]) if isinstance(primals[1], list) else primals[1],
        ),
        None,
    ),
)


def _gather_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, indices, axis = primals
    axis %= x.rank
    index_rank = indices.rank
    # Put the index dims in front, where scatter_nd_add expects them.
    order = [
        *range(axis, axis + index_rank),
        *range(axis),
        *range(axis + index_rank, cotangent.rank),
    ]
    front = [axis, *range(axis), *range(axis + 1, x.rank)]
    back = [*range(1, axis + 1), 0, *range(axis + 1, x.rank)]
    acc = _accumulation_dtype(x.dtype)
    added = F.scatter_nd_add(
        F.cast(F.permute(F.zeros_like(x), front), acc),
        F.cast(F.permute(cotangent, order), acc),
        F.unsqueeze(indices, -1),
    )
    return F.cast(F.permute(added, back), x.dtype), None, None


register_vjp(F.gather, _gather_vjp)


def _gather_nd_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, indices, batch_dims = primals
    if batch_dims:
        # Each index also names its batch position.
        first = indices[..., 0:1]
        indices = F.concat(
            [
                *(iota(first, j) for j in range(batch_dims)),
                F.cast(indices, DType.int64),
            ],
            -1,
        )
    acc = _accumulation_dtype(x.dtype)
    added = F.scatter_nd_add(
        F.cast(F.zeros_like(x), acc), F.cast(cotangent, acc), indices
    )
    return F.cast(added, x.dtype), None, None


register_vjp(F.gather_nd, _gather_nd_vjp)
register_vjp(
    F.scatter,
    lambda primals, out, cotangent: (
        F.scatter(cotangent, F.zeros_like(primals[1]), primals[2], primals[3]),
        gather_elements(cotangent, primals[2], primals[3]),
        None,
        None,
    ),
)
register_vjp(
    F.scatter_add,
    lambda primals, out, cotangent: (
        cotangent,
        gather_elements(cotangent, primals[2], primals[3]),
        None,
        None,
    ),
)
register_vjp(
    F.scatter_nd,
    lambda primals, out, cotangent: (
        F.scatter_nd(cotangent, F.zeros_like(primals[1]), primals[2]),
        F.gather_nd(cotangent, primals[2]),
        None,
    ),
)
register_vjp(
    F.scatter_nd_add,
    lambda primals, out, cotangent: (
        cotangent,
        F.gather_nd(cotangent, primals[2]),
        None,
    ),
)


def _top_k_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, _k, axis = primals
    _, indices = out
    added = F.scatter_add(F.zeros_like(x), cotangent[0], indices, axis)
    return added, None, None


register_vjp(F.top_k, _top_k_vjp)
register_vjp(F.bottom_k, _top_k_vjp)


# Collectives.


def _collective_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    """Returns the cotangent of a collective, placed as its input was.

    A collective keeps the global value, so nothing else changes; each
    summand of a Partial input gets all of it.
    """
    target = cotangent_mapping(primals[0])
    return (
        F.transfer_to(cotangent, target),
        *([None] * (len(primals) - 1)),
    )


for op in (
    F.transfer_to, F.allreduce_sum,
    F.allgather, F.reduce_scatter,
    F.distributed_broadcast,
):  # fmt: skip
    register_vjp(op, _collective_vjp)
register_vjp(
    F.all_to_all,
    lambda primals, out, cotangent: (
        F.all_to_all(cotangent, primals[2], primals[1], primals[3]),
        None,
        None,
        None,
    ),
)


# Writes.

# A write records the destination's new version: its cotangent goes to the
# written values, and to the old version where nothing was written.
register_vjp(F.buffer_store, lambda primals, out, cotangent: (None, cotangent))


def _store_slice_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    _destination, _source, indices = primals
    cotangent = _replicated(cotangent)
    written = cotangent[
        (tuple(indices) if isinstance(indices, list) else indices)
    ]
    return cotangent - slice_scatter(cotangent, written, indices), written, None


register_vjp(F.buffer_store_slice, _store_slice_vjp)


# Differentiation control.

register_vjp(stop_gradient, lambda primals, out, cotangent: None)
