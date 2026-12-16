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

"""Implements ``remat``, which recomputes a function in the backward pass."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from max import tree
from max.functional.dispatch import _op
from max.tensor import compilation

from ._vjp import register_vjp, vjp

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _remat(fn: Callable[..., Any]) -> Any:
    """Returns ``fn`` as an op that a compiled graph calls as a subgraph.

    Each rule of the op transforms ``fn`` itself, and is rematerialized the
    same way when first used, so a transform of a rule is a subgraph call
    too. Inlining the recomputation would let the compiler merge it with the
    forward pass.
    """

    def fn_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
        _, pullback = vjp(fn, *primals)
        return pullback(cotangent)

    # A subgraph of a rule is named after it.
    name = getattr(fn, "__name__", "fn")
    fn_vjp.__name__ = f"{name}_vjp"
    op = _op(compilation.as_subgraph(fn))
    # The rule is one op, made at its first use. It is held by this op's
    # rule only, so it goes when the op does.
    rule = functools.cache(lambda: _remat(fn_vjp))
    register_vjp(op, lambda *rule_args: rule()(*rule_args))
    return op


def remat(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Returns ``fn`` as an op that is recomputed in the backward pass.

    This is rematerialization, also called checkpointing. Each call of the
    result is one op. Differentiation keeps the op's inputs instead of the
    values computed inside ``fn``, and the op's vjp rule runs ``fn`` again
    under :func:`vjp`, which recomputes them. That trades one more
    evaluation of ``fn`` for the memory of its activations; values and
    gradients are unchanged.

    Whether memory is saved depends on how the graph is built:

    - In a compiled graph, ``fn`` is one subgraph that every call of the
      result calls, as :func:`max.tensor.compilation.as_subgraph` stages
      it, and so is each rule. The compiler does not merge ops across a
      call, so the recomputation stays and the memory is saved.
    - Where subgraphs are not staged, such as inside another subgraph,
      under ``lazy()`` or with ``allow_subgraphs=False``, ``fn`` runs inline
      and the compiler merges the recomputation with the forward pass, so
      no memory is saved. Of two nested ``remat`` calls, only the outer one
      saves memory in a compiled graph.
    - Run eagerly, a ``remat`` inside another recomputes once per level.

    .. code-block:: python

        from max import functional as F
        from max.transforms import grad, remat
        from max.tensor import Tensor

        layer = remat(lambda x, w: F.tanh(F.matmul(x, w)))
        loss = lambda x, w: F.sum(layer(layer(x, w), w), axis=None)
        x, w = Tensor([[1.0, 2.0]]), Tensor([[0.5, 0.0], [0.0, 0.5]])
        gradient = grad(loss, argnums=1)(x, w)  # the gradient without remat

    Wrap a function once and call the result from every call site: each
    wrapped function gets its own subgraphs. ``fn`` may be a module: its
    weights then become inputs of the op, so they can be differentiated. A
    tensor is differentiated whether it is passed by position or by keyword.
    A plain closure over a differentiated tensor is refused; pass the tensor
    as an argument instead.

    Args:
        fn: The function or module to recompute.

    Returns:
        A function with the signature of ``fn``.
    """
    # The op takes the positional and the keyword arguments as two operands,
    # so a tensor is differentiated however it is passed. A module's weights
    # are not arguments, so the module is passed as an operand too.
    if tree.is_node(fn):

        def call_module(module: Any, args: Any, kwargs: Any) -> Any:
            return module(*args, **kwargs)

        call_module.__name__ = type(fn).__name__
        module_op = _remat(call_module)

        @functools.wraps(fn)
        def call_with_module(*args: Any, **kwargs: Any) -> Any:
            return module_op(fn, args, kwargs)

        return call_with_module

    def call_fn(args: Any, kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    call_fn.__name__ = getattr(fn, "__name__", "fn")
    op = _remat(call_fn)

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        return op(args, kwargs)

    return call
