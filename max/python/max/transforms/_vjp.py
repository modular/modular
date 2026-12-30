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

"""Implements reverse-mode differentiation with a tape of op calls.

A ``TracedTensor`` holds a primal and its key on the tape. The vjp
interpreter runs each op on the primals and records it. The pullback walks
the tape in reverse and calls each op's vjp rule. The rules run on the
interpreter below, so an outer vjp records them in turn.
"""

from __future__ import annotations

import inspect
import weakref
from collections.abc import Callable
from typing import Any

from max import functional as F
from max import tree
from max.functional.dispatch import _Interpreter
from max.tensor.sharding import DeviceMapping, Partial, Replicated
from max.tensor.sharding.per_shard_dim import global_shape
from max.tensor.tensor import Tensor

from ._common import TransformedTensor, check_is_op, is_float
from ._ops import slice_scatter

# Weakly keyed: remat makes an op per function, and its rule goes with it.
vjp_rules: weakref.WeakKeyDictionary[Callable[..., Any], Callable[..., Any]] = (
    weakref.WeakKeyDictionary()
)


def register_vjp(op: Callable[..., Any], rule: Callable[..., Any]) -> None:
    """Registers ``rule`` as the vjp rule of ``op``.

    The rule is called as ``rule(primals, out, cotangent, **params)``, as
    :mod:`max.transforms` describes. ``cotangent`` has the structure of
    ``out``, and the rule returns one cotangent per entry of ``primals``,
    with ``None`` for a non-tensor or an input that gets no cotangent.

    Args:
        op: The op, such as one that :func:`max.functional.functional`
            returns.
        rule: The function that returns the cotangents of a call of ``op``.

    Raises:
        TypeError: If ``op`` is not an op.
        ValueError: If ``op`` already has a vjp rule.
    """
    check_is_op(op)
    if op in vjp_rules:
        name = getattr(op, "__name__", repr(op))
        raise ValueError(f"{name!r} already has a vjp rule")
    vjp_rules[op] = rule


class TracedTensor(TransformedTensor):
    """A tensor that a ``vjp`` owns: a primal and its key on the tape."""

    def __init__(
        self, primal: Tensor, key: object, interpreter: VJPInterpreter
    ) -> None:
        self._primal = primal
        self._key = key
        self._interpreter = interpreter


def cotangent_mapping(primal: Tensor) -> DeviceMapping:
    """Returns the placement of a cotangent of ``primal``.

    A Partial tensor is the sum of its per-device summands, so each summand
    has the cotangent of the sum: the cotangent is Replicated where
    ``primal`` is Partial.
    """
    placements = [
        Replicated() if isinstance(p, Partial) else p for p in primal.placements
    ]
    return DeviceMapping(primal.mesh, tuple(placements))


def cotangent_full_like(primal: Tensor, value: float) -> Tensor:
    """Returns a cotangent of ``primal`` with every element set to ``value``."""
    if not primal.is_distributed or not any(
        isinstance(p, Partial) for p in primal.placements
    ):
        return F.full_like(primal, value)
    # Every device holds the whole of a Partial tensor's shape.
    return F.full(
        global_shape(primal.shape),
        value,
        dtype=primal.dtype,
        device=cotangent_mapping(primal),
    )


class VJPInterpreter(_Interpreter):
    """Records each op call of one ``vjp`` on a tape."""

    def __init__(self) -> None:
        # One entry per call: the op, its primals and params one level down,
        # its result, and the key of each tensor in the primals and in the
        # result, or None.
        self.tape: list[tuple[Any, ...]] = []

    def owns(self, value: object) -> bool:
        return isinstance(value, TracedTensor) and value._interpreter is self

    def traced(self, x: Any) -> Any:
        """Returns ``x`` with each float tensor on the tape under a new key."""
        return tree.map(
            lambda t: TracedTensor(t, object(), self) if is_float(t) else t,
            x,
            leaf=Tensor,
        )

    def handle(
        self, op: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        if op not in vjp_rules:
            raise NotImplementedError(f"'vjp' has no rule for {op.__name__!r}")
        bound = inspect.signature(op).bind(*args, **kwargs)
        bound.apply_defaults()
        primals, params = bound.args, bound.kwargs
        values = tree.map(
            lambda t: t._primal if self.owns(t) else t, primals, leaf=Tensor
        )
        keys_in = tree.map(lambda t: t._key if self.owns(t) else None, primals)
        if op in (F.buffer_store, F.buffer_store_slice):
            # A write makes a new version of the destination, under a new
            # key. No buffer is written: the tape holds the old version, and
            # the rules of earlier entries read it.
            destination = primals[0]
            before, source = values[:2]
            if not self.owns(destination):
                raise ValueError(
                    f"{op.__name__}: writes a traced value into a tensor that "
                    "is not traced, so its gradient would be lost"
                )
            if op is F.buffer_store:
                after = source
            else:
                indices = values[2]
                written = slice_scatter(before, F.ones_like(source), indices)
                after = F.where(
                    written > 0, slice_scatter(before, source, indices), before
                )
            if after.layout != before.layout:
                raise ValueError(
                    f"{op.__name__}: under vjp the written value must have "
                    f"the destination's layout, {before.layout}; it has "
                    f"{after.layout}"
                )
            destination._primal = after
            destination._key = object()
            self.tape.append(
                (op, values, params, after, keys_in, destination._key)
            )
            return None
        out = op(*values, **params)
        traced = self.traced(out)
        keys_out = tree.map(lambda t: t._key if self.owns(t) else None, traced)
        if any(key is not None for key in tree.leaves(keys_out)):
            self.tape.append((op, values, params, out, keys_in, keys_out))
        return traced

    def backward_pass(
        self, keys_out: Any, cotangent_out: Any
    ) -> dict[object, Any]:
        """Returns the cotangent of each key on the tape.

        ``cotangent_out`` has the structure of ``keys_out``, the keys of the
        output of the function.
        """
        cotangents: dict[object, Any] = {}

        def accumulate(cotangent: Any, keys: Any) -> None:
            # One cotangent stands for every key of the subtree it is given for.
            for key in tree.leaves(keys):
                if key is not None and cotangent is not None:
                    cotangents[key] = (
                        cotangents[key] + cotangent
                        if key in cotangents
                        else cotangent
                    )

        tree.map(
            lambda key, cotangent: accumulate(cotangent, key),
            keys_out,
            cotangent_out,
        )
        for op, primals, params, out, keys_in, keys in reversed(self.tape):
            incoming = tree.map(lambda key: cotangents.pop(key, None), keys)
            if all(c is None for c in tree.leaves(incoming)):
                continue
            # The rule gets zeros for a float output that nothing used.
            cotangent = tree.map(
                lambda c, t: (
                    cotangent_full_like(t, 0)
                    if c is None and is_float(t)
                    else c
                ),
                incoming,
                out,
            )
            tree.map(
                accumulate,
                vjp_rules[op](primals, out, cotangent, **params),
                keys_in,
            )
        return cotangents


def vjp(
    fn: Callable[..., Any], *primals: Any, has_aux: bool = False
) -> tuple[Any, ...]:
    """Returns ``fn(*primals)`` and its pullback: reverse-mode differentiation.

    Let ``J`` be the Jacobian of ``fn`` at ``primals``, with the output's and
    the arguments' elements flattened. The pullback maps a cotangent ``u``,
    shaped like the output, to the vector-Jacobian product ``u^T J``,
    returned as one cotangent per argument. Its cost is a small constant
    multiple of one evaluation of ``fn``, independent of the number of
    arguments. :func:`grad` is the pullback of the cotangent ``1``.

    A write to a tensor of ``fn``, such as ``x[0:1] = y``, makes a new value
    of that tensor inside ``fn`` and writes no buffer, so an argument that
    ``fn`` writes to is unchanged for the caller.

    .. code-block:: python

        from max.transforms import vjp
        from max.tensor import Tensor

        out, pullback = vjp(lambda x: x * x, Tensor([1.0, 2.0]))  # [1, 4]
        (x_cotangent,) = pullback(Tensor([1.0, 1.0]))  # 2 * x = [2, 4]

    Args:
        fn: The function to differentiate. It takes and returns tensors,
            possibly inside lists, tuples, dicts or modules.
        primals: The arguments to evaluate ``fn`` at, one per positional
            parameter of ``fn``.
        has_aux: Whether ``fn`` returns ``(output, aux)``, where only
            ``output`` is differentiated. Defaults to ``False``.

    Returns:
        A tuple ``(primal_out, pullback)``, or ``(primal_out, pullback, aux)``
        when ``has_aux`` is ``True``. ``pullback`` takes a cotangent with the
        structure of ``primal_out`` and returns a tuple with one cotangent
        per argument, in the structure of that argument and with its
        placement. In both, ``None`` is a symbolic zero: the pullback
        returns it for a tensor that no cotangent reached, and for any value
        that is not a float tensor, such as an index or a Python number.

    Raises:
        NotImplementedError: If ``fn`` calls an op that has no vjp rule.
        ValueError: If ``fn`` reads a tensor of a transform that is no longer
            running, for example through a closure, or if ``pullback``
            receives a cotangent that does not have the structure of
            ``primal_out``.
    """
    interpreter = VJPInterpreter()
    traced = interpreter.traced(primals)
    # Read before fn runs: a write inside fn gives its destination a new key.
    keys_in = tree.map(
        lambda t: t._key if interpreter.owns(t) else None, traced
    )
    with interpreter:
        out = fn(*traced)
    out, aux = out if has_aux else (out, None)
    keys_out = tree.map(lambda t: t._key if interpreter.owns(t) else None, out)

    def pullback(cotangent_out: Any) -> Any:
        cotangents = interpreter.backward_pass(keys_out, cotangent_out)

        def cotangent_of(key: object, primal: Any) -> Any:
            if key not in cotangents:
                return None
            cotangent = cotangents[key]
            if primal.is_distributed and cotangent.mapping != cotangent_mapping(
                primal
            ):
                return F.transfer_to(cotangent, cotangent_mapping(primal))
            return cotangent

        return tree.map(cotangent_of, keys_in, primals)

    primal_out = tree.map(
        lambda t: t._primal if interpreter.owns(t) else t, out, leaf=Tensor
    )
    if has_aux:
        aux = tree.map(
            lambda t: t._primal if interpreter.owns(t) else t, aux, leaf=Tensor
        )
        return primal_out, pullback, aux
    return primal_out, pullback
