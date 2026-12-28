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

"""Defines what the transforms share: the tracer base and tensor helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from max import functional as F
from max.dtype import DType
from max.functional.dispatch import _Interpreter
from max.tensor.tensor import Tensor
from typing_extensions import Self


class TransformedTensor(Tensor):
    """A tensor that a transform owns, also called a tracer.

    It wraps ``_primal``, the value as the interpreter below sees it, and
    reports that value's shape, dtype and placement. Its data cannot be read
    inside the transform.
    """

    _interpreter: _Interpreter
    _primal: Tensor

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        return object.__new__(cls)

    def _no_data(self) -> Any:
        raise TypeError(
            "A tensor of a transform has no data to read. Use tensor "
            "operations on it inside the transform. This also happens when "
            "its transform has returned, or when a function that runs below "
            "the transform, such as one given to remat, reads it without "
            "receiving it as an argument."
        )

    _state = property(_no_data)
    _storages = property(_no_data)

    shape = property(lambda self: self._primal.shape)
    dtype = property(lambda self: self._primal.dtype)
    _mapping = property(lambda self: self._primal.mapping)
    real = property(lambda self: self._primal.real)

    def __bool__(self) -> bool:
        raise TypeError(
            "A tensor inside a transform has no truth value; select with "
            "F.where instead of branching on it."
        )


def check_is_op(op: Callable[..., Any]) -> None:
    """Raises ``TypeError`` if ``op`` does not dispatch, so no rule could run.

    A wrapper such as ``F.add`` only calls an op; a rule must be registered
    on the op it calls.
    """
    if "_body" not in getattr(op, "__dict__", {}):
        name = getattr(op, "__name__", repr(op))
        raise TypeError(
            f"{name!r} is not an op, so a rule for it would never run; "
            "register the rule on the op it calls"
        )


def is_float(value: object) -> bool:
    """Returns whether ``value`` is a tensor with a floating-point dtype."""
    return isinstance(value, Tensor) and value.dtype.is_float()


def iota(like: Tensor, axis: int) -> Tensor:
    """Returns each element's index along ``axis``."""
    ones = F.cast(F.ones_like(like), DType.int64)
    return F.cumsum(ones, axis) - ones


def gather_elements(x: Tensor, indices: Tensor, axis: int) -> Tensor:
    """Returns ``x`` at ``indices`` along ``axis``, element by element."""
    grid = [iota(indices, d) for d in range(indices.rank)]
    grid[axis % indices.rank] = F.cast(indices, DType.int64)
    return F.gather_nd(x, F.stack(grid, -1))
