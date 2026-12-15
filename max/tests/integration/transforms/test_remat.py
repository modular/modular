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
"""Tests remat: its values and gradients, and the subgraphs it stages."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from max import functional as F
from max.nn import Linear
from max.tensor import Tensor
from max.tensor.compilation import stage
from max.transforms import grad, remat
from transform_cases import (
    Case,
    assert_matches,
    case_params,
    draw,
    outputs,
    split_inputs,
    subgraph_calls,
    total,
    uniform,
)


def _tanh_layer(x: Tensor, w: Tensor) -> Tensor:
    return F.tanh(F.matmul(x, w))


def test_remat_differentiates_keyword_arguments() -> None:
    x, w = Tensor(uniform(2, 3)), Tensor(uniform(3, 3))
    layer = remat(_tanh_layer)

    def loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(layer(layer(x, w=w), w=w), axis=None)

    def plain_loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(_tanh_layer(_tanh_layer(x, w), w), axis=None)

    assert_matches(
        grad(loss, argnums=(0, 1))(x, w), grad(plain_loss, argnums=(0, 1))(x, w)
    )

    # A keyword-only tensor is an operand too.
    squared = remat(lambda *, x: x * x)
    assert_matches(
        grad(lambda x: F.sum(squared(x=x), axis=None))(x), 2.0 * x.to_numpy()
    )


def test_remat_stages_each_call_and_each_rule_as_a_subgraph() -> None:
    x, w = Tensor(uniform(2, 3)), Tensor(uniform(3, 3))
    layer = remat(_tanh_layer)

    def loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(layer(layer(x, w), w), axis=None)

    def plain_loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(_tanh_layer(_tanh_layer(x, w), w), axis=None)

    assert_matches(
        grad(loss, argnums=1)(x, w), grad(plain_loss, argnums=1)(x, w)
    )

    # The body and its backward are each one subgraph, called once per
    # layer. The backward runs the body again, so tanh is in both.
    staged = stage(grad(loss, argnums=(0, 1)))(x.layout, w.layout)
    assert subgraph_calls(staged, "tanh_layer") == 2
    assert subgraph_calls(staged, "tanh_layer_vjp") == 2
    assert str(staged).count("mo.tanh") == 2

    # Without subgraphs the recomputation is inline: two more tanh.
    inline = stage(grad(loss, argnums=(0, 1)), allow_subgraphs=False)
    assert str(inline(x.layout, w.layout)).count("mo.tanh") == 4

    # A transform of a rule is a subgraph call too.
    def gradient_norm(x: Tensor, w: Tensor) -> Tensor:
        gradient = grad(loss)(x, w)
        return F.sum(gradient * gradient, axis=None)

    second = stage(grad(gradient_norm, argnums=1))(x.layout, w.layout)
    assert subgraph_calls(second, "tanh_layer_vjp_vjp")

    # A module's weights reach the subgraph as arguments, so they get a
    # gradient.
    linear = Linear(3, 2, bias=False)
    weight = linear.weight

    def of_weight(
        wrap: Callable[..., Any],
    ) -> Callable[[Tensor, Tensor], Tensor]:
        def summed(x: Tensor, weight: Tensor) -> Tensor:
            linear.weight = weight
            return F.sum(wrap(linear)(x), axis=None)

        return summed

    assert_matches(
        grad(of_weight(remat), argnums=1)(x, weight),
        grad(of_weight(lambda module: module), argnums=1)(x, weight),
    )
    staged = stage(grad(of_weight(remat), argnums=1))(x.layout, weight.layout)
    assert subgraph_calls(staged, "Linear_vjp") == 1


def _ignores_b(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return F.matmul(x, a)


def test_a_rule_subgraph_returns_only_what_depends_on_the_cotangent() -> None:
    # ``b`` gets a gradient outside the layer and none inside. Zeros
    # returned for it would be a result of the backward subgraph that
    # ignores the cotangent, added to a value of the caller.
    layer = remat(_ignores_b)

    def loss(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
        y = F.matmul(layer(x, a, b), b)
        return F.sum(y * y, axis=None)

    def plain_loss(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
        y = F.matmul(_ignores_b(x, a, b), b)
        return F.sum(y * y, axis=None)

    a, b, x = (Tensor(uniform(*s)) for s in ((3, 3), (3, 4), (2, 3)))
    assert_matches(
        grad(loss, argnums=(0, 1))(a, b, x),
        grad(plain_loss, argnums=(0, 1))(a, b, x),
    )

    staged = str(
        stage(grad(loss, argnums=(0, 1)))(a.layout, b.layout, x.layout)
    )
    # The cotangents of ``x`` and ``a``.
    assert _vjp_results(staged, "ignores_b_vjp").count("!mo.tensor") == 2
    caller = staged[staged.index("mo.graph @loss") :].split("mo.graph @")[1]
    after_call = caller[caller.index("mo.call @ignores_b_vjp") :]
    assert "rmo.add" not in after_call


def _vjp_results(staged: object, symbol: str) -> str:
    """Returns the result types of the subgraph ``symbol``."""
    (results,) = re.findall(
        rf"mo\.graph @{symbol}\(.*?\) -> (.*?) (?:attributes )?{{", str(staged)
    )
    return results


@pytest.mark.parametrize("case", case_params())
def test_each_op_is_recomputed_like_it_is_computed(case: Case) -> None:
    # The layer takes one more float input than the op reads, of a size
    # that no other value has. The loss reads it outside the layer.
    floats, indices = split_inputs(case, draw(case))
    float_outputs = outputs(case, indices)
    inputs = [Tensor(f) for f in floats] + [Tensor(uniform(7))]

    def layer(*floats: Tensor) -> list[Tensor]:
        return float_outputs(*floats[:-1])

    def loss_of(layer: Callable[..., Any]) -> Callable[..., Tensor]:
        def loss(*floats: Tensor) -> Tensor:
            squares = [total(o * o) for o in layer(*floats)]
            return sum(squares, total(floats[-1] * floats[-1]))

        return loss

    every = tuple(range(len(inputs)))
    remat_loss = loss_of(remat(layer))
    assert_matches(
        grad(remat_loss, argnums=every)(*inputs),
        grad(loss_of(layer), argnums=every)(*inputs),
    )
    staged = stage(grad(remat_loss, argnums=every))(*(t.layout for t in inputs))
    assert subgraph_calls(staged, "layer_vjp") == 1
    assert "[7]" not in _vjp_results(staged, "layer_vjp")


def test_remat_takes_what_gets_no_gradient_and_returns_what_nobody_reads() -> (
    None
):
    x, w = Tensor(uniform(2, 3)), Tensor(uniform(3, 4))
    mask = Tensor(np.array([[True, False], [True, True]]))
    columns = Tensor(np.array([3, 1]))

    def layer(
        x: Tensor, w: Tensor, mask: Tensor, columns: Tensor
    ) -> tuple[Tensor, Tensor]:
        y = F.matmul(x, w)
        kept = F.where(mask, F.gather(y, columns, axis=1), F.zeros_like(mask))
        return kept, F.exp(y)

    def loss_of(layer: Callable[..., Any]) -> Callable[..., Tensor]:
        def loss(x: Tensor, w: Tensor) -> Tensor:
            # The second output is not read.
            kept, _ = layer(x, w, mask, columns)
            return F.sum(kept * kept, axis=None)

        return loss

    remat_loss = loss_of(remat(layer))
    assert_matches(
        grad(remat_loss, argnums=(0, 1))(x, w),
        grad(loss_of(layer), argnums=(0, 1))(x, w),
    )


def test_a_weight_read_inside_and_outside_a_remat_layer_gets_both_gradients() -> (
    None
):
    x, w = Tensor(uniform(2, 3)), Tensor(uniform(3, 3))
    layer = remat(_tanh_layer)

    def loss_of(layer: Callable[..., Any]) -> Callable[..., Tensor]:
        def loss(x: Tensor, w: Tensor) -> Tensor:
            y = F.matmul(layer(x, w), w)
            return F.sum(y * y, axis=None)

        return loss

    assert_matches(
        grad(loss_of(layer), argnums=(0, 1))(x, w),
        grad(loss_of(_tanh_layer), argnums=(0, 1))(x, w),
    )


def test_a_nested_remat_recomputes_once_per_level() -> None:
    x, w = Tensor(uniform(2, 3)), Tensor(uniform(3, 3))
    inner = remat(_tanh_layer)

    def two_layers(x: Tensor, w: Tensor) -> Tensor:
        return inner(inner(x, w), w)

    loss = lambda x, w: F.sum(remat(two_layers)(x, w), axis=None)
    assert_matches(
        grad(loss, argnums=1)(x, w),
        grad(
            lambda x, w: F.sum(_tanh_layer(_tanh_layer(x, w), w), axis=None),
            argnums=1,
        )(x, w),
    )
    # Only the outer remat is a subgraph. Its backward runs the two inner
    # calls again and their own recomputation inline: 2 + 2 + 2 tanh.
    staged = stage(grad(loss, argnums=(0, 1)))(x.layout, w.layout)
    assert subgraph_calls(staged, "two_layers") == 1
    assert subgraph_calls(staged, "two_layers_vjp") == 1
    assert subgraph_calls(staged, "tanh_layer") == 0
    assert str(staged).count("mo.tanh") == 6
