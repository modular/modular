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

"""Defines the derivatives that forward and reverse mode share.

Each table gives the partial derivatives of elementwise ops. The vjp rule of
such an op multiplies the cotangent by them, and the jvp rule the tangent.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from max import functional as F
from max.tensor.sharding.per_shard_dim import global_shape
from max.tensor.tensor import Tensor


def _gelu_derivative(
    x: Tensor, out: Tensor, approximate: str = "none"
) -> Tensor:
    if approximate == "quick":
        s = F.sigmoid(1.702 * x)
        return s + 1.702 * x * s * (1.0 - s)
    if approximate == "tanh":
        c = math.sqrt(2.0 / math.pi)
        t = F.tanh(c * (x + 0.044715 * x * x * x))
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (
            1.0 + 3.0 * 0.044715 * x * x
        )
    cdf = 0.5 * (1.0 + F.erf(x * (1.0 / math.sqrt(2.0))))
    return cdf + x * F.exp(-0.5 * x * x) * (1.0 / math.sqrt(2.0 * math.pi))


def _silu_derivative(x: Tensor, out: Tensor) -> Tensor:
    s = F.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


# d(out)/d(x) of each element-by-element op of one tensor, as a
# function of ``x``, ``out`` and the op's other arguments.
UNARY_DERIVATIVES: dict[Callable[..., Any], Callable[..., Tensor]] = {
    F.exp: lambda x, out: out,
    F.log: lambda x, out: 1.0 / x,
    F.log1p: lambda x, out: 1.0 / (1.0 + x),
    F.sin: lambda x, out: F.cos(x),
    F.cos: lambda x, out: -F.sin(x),
    F.tanh: lambda x, out: 1.0 - out * out,
    F.sqrt: lambda x, out: 0.5 / out,
    F.rsqrt: lambda x, out: -0.5 * out / x,
    F.erf: lambda x, out: (2.0 / math.sqrt(math.pi)) * F.exp(-x * x),
    F.atanh: lambda x, out: 1.0 / (1.0 - x * x),
    F.relu: lambda x, out: F.cast(x > 0, x.dtype),
    F.abs: lambda x, out: F.cast(x > 0, x.dtype) - F.cast(x < 0, x.dtype),
    F.sigmoid: lambda x, out: out * (1.0 - out),
    F.silu: _silu_derivative,
    F.acos: lambda x, out: -F.rsqrt(1.0 - x * x),
    F.gelu: _gelu_derivative,
}


# d(out)/d(lhs) and d(out)/d(rhs) of each element-by-element op of
# two tensors; ``None`` for no derivative.
BINARY_DERIVATIVES: dict[
    Callable[..., Any],
    tuple[Callable[..., Tensor] | None, Callable[..., Tensor] | None],
] = {
    F.mul: (lambda lhs, rhs, out: rhs, lambda lhs, rhs, out: lhs),
    F.div: (
        lambda lhs, rhs, out: 1.0 / rhs,
        lambda lhs, rhs, out: -out / rhs,
    ),
    F.pow: (
        lambda lhs, rhs, out: rhs * F.pow(lhs, rhs - 1.0),
        lambda lhs, rhs, out: (
            out * (F.log(lhs) if isinstance(lhs, Tensor) else math.log(lhs))
        ),
    ),
    F.mod: (
        lambda lhs, rhs, out: F.ones_like(out),
        lambda lhs, rhs, out: -F.floor_div(lhs, rhs),
    ),
    # Tied operands share the derivative equally, as tied elements of a
    # reduction do.
    F.elementwise_max: (
        lambda lhs, rhs, out: (
            F.cast(lhs > rhs, out.dtype) + 0.5 * F.cast(lhs == rhs, out.dtype)
        ),
        lambda lhs, rhs, out: (
            F.cast(lhs < rhs, out.dtype) + 0.5 * F.cast(lhs == rhs, out.dtype)
        ),
    ),
    F.elementwise_min: (
        lambda lhs, rhs, out: (
            F.cast(lhs < rhs, out.dtype) + 0.5 * F.cast(lhs == rhs, out.dtype)
        ),
        lambda lhs, rhs, out: (
            F.cast(lhs > rhs, out.dtype) + 0.5 * F.cast(lhs == rhs, out.dtype)
        ),
    ),
}


# Ops whose results carry no derivative: a step function, or a
# result that is not a float.
ZERO_DERIVATIVE_OPS: set[Callable[..., Any]] = {
    F.floor, F.ceil, F.round, F.trunc, F.is_inf, F.is_nan, F.logical_not,
    F.floor_div, F.equal, F.not_equal,
    F.greater, F.greater_equal, F.logical_and,
    F.logical_or, F.logical_xor, F.argmax,
    F.argmin, F.argsort, F.nonzero, F.full_like,
}  # fmt: skip


def leave_one_out_product(x: Tensor, axis: int | None) -> Tensor:
    """Returns, for each element, the product of the others along ``axis``.

    The axis is halved until one element is left: the others of an element
    are the others in its half, times the whole other half. That is a
    product of the elements themselves, with no division and no test for
    zero, so it is exact at a zero and can be differentiated again. The
    axis needs a static size.
    """
    if axis is None:
        return F.reshape(
            leave_one_out_product(F.reshape(x, [-1]), 0), global_shape(x.shape)
        )
    size = int(global_shape(x.shape)[axis])
    if size == 1:
        return F.ones_like(x)
    head, tail = F.split(x, [size // 2, size - size // 2], axis)
    return F.concat(
        [
            leave_one_out_product(head, axis) * F.prod(tail, axis),
            leave_one_out_product(tail, axis) * F.prod(head, axis),
        ],
        axis,
    )
