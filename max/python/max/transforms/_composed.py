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


"""Implements the gradient as the pullback of the cotangent one."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any

from max import tree
from max.tensor.tensor import Tensor

from ._common import is_float
from ._vjp import cotangent_full_like, vjp


def _differentiated(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    argnums: int | Sequence[int],
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Returns ``fn`` as a function of its ``argnums`` arguments, and them."""
    positions = (argnums,) if isinstance(argnums, int) else tuple(argnums)

    def of_differentiated(*values: Any) -> Any:
        full = list(args)
        for position, value in zip(positions, values, strict=True):
            full[position] = value
        return fn(*full, **kwargs)

    return of_differentiated, tuple(args[p] for p in positions)


def value_and_grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Returns a function that computes ``fn`` and its gradient in one pass.

    The value is the output of the forward pass that the gradient pulls back
    through, so the pair costs the same as :func:`grad` alone.

    .. code-block:: python

        from max import functional as F
        from max.transforms import value_and_grad
        from max.tensor import Tensor

        square_sum = lambda x: F.sum(x * x, axis=None)
        value, gradient = value_and_grad(square_sum)(Tensor([1.0, 2.0]))
        # value: [5], gradient: 2 * x = [2, 4]

    Args:
        fn: The function to differentiate. It returns a float tensor with
            one element, or ``(output, aux)`` when ``has_aux`` is ``True``.
        argnums: The index, or indices, of the positional arguments to
            differentiate. Defaults to ``0``.
        has_aux: Whether ``fn`` returns ``(output, aux)``, where only
            ``output`` is differentiated. Defaults to ``False``.

    Returns:
        A function that returns ``(value, gradient)``, or
        ``((value, aux), gradient)`` when ``has_aux`` is ``True``. The
        gradient has the structure of the differentiated argument, or is a
        tuple with one entry per index when ``argnums`` is a sequence.

    Raises:
        TypeError: If no differentiated argument holds a float tensor, or if
            ``fn`` does not return a tensor with one element.
    """

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        f, primals = _differentiated(fn, args, kwargs, argnums)
        if not any(is_float(t) for t in tree.leaves(primals, leaf=Tensor)):
            raise TypeError("grad needs float inputs")
        out, pullback, *aux = vjp(f, *primals, has_aux=has_aux)
        if not isinstance(out, Tensor) or any(d != 1 for d in out.shape):
            raise TypeError("grad needs a function returning one element")
        # A float tensor that ``out`` does not depend on has a zero gradient.
        grads = tree.map(
            lambda gradient, primal: (
                cotangent_full_like(primal, 0)
                if gradient is None and is_float(primal)
                else gradient
            ),
            pullback(cotangent_full_like(out, 1)),
            primals,
        )
        grads = grads[0] if isinstance(argnums, int) else grads
        return ((out, aux[0]) if has_aux else out), grads

    return call


def grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Returns a function that computes the gradient of ``fn``.

    The gradient is the pullback of :func:`vjp` applied to a cotangent of
    one, so it has the structure, shapes and placement of the arguments it
    is taken for.

    .. code-block:: python

        from max import functional as F
        from max.transforms import grad
        from max.tensor import Tensor

        square_sum = lambda x: F.sum(x * x, axis=None)
        gradient = grad(square_sum)(Tensor([1.0, 2.0]))  # 2 * x = [2, 4]

    Args:
        fn: The function to differentiate. It returns a float tensor with
            one element, such as a loss, or ``(output, aux)`` when
            ``has_aux`` is ``True``.
        argnums: The index, or indices, of the positional arguments to
            differentiate. Defaults to ``0``.
        has_aux: Whether ``fn`` returns ``(output, aux)``, where only
            ``output`` is differentiated. Defaults to ``False``.

    Returns:
        A function with the arguments of ``fn``. For an ``int`` ``argnums``,
        it returns the gradient of that argument; for a sequence, a tuple
        with one gradient per index. With ``has_aux``, it returns
        ``(gradient, aux)``.

    Raises:
        TypeError: If no differentiated argument holds a float tensor, or if
            ``fn`` does not return a tensor with one element.
    """
    value_and_gradient = value_and_grad(fn, argnums, has_aux)

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        value, gradient = value_and_gradient(*args, **kwargs)
        return (gradient, value[1]) if has_aux else gradient

    return call
