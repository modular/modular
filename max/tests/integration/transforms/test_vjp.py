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
"""Tests reverse mode: every vjp rule, on one device and on two."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.functional.dispatch import _op
from max.tensor import Tensor
from max.tensor.compilation import stage
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded, TensorLayout
from max.transforms import grad, register_vjp, value_and_grad, vjp
from transform_cases import (
    CASES,
    RANDOM,
    Case,
    assert_matches,
    case_params,
    draw,
    loss,
    split_inputs,
    torch_loss,
    total,
    uniform,
)

_SPLIT = DeviceMapping(DeviceMesh((CPU(), CPU()), (2,), ("dp",)), (Sharded(0),))


def _gradients(case: Case, floats: list[Tensor], indices: list[Any]) -> Any:
    every = tuple(range(len(floats)))
    return grad(loss(case, indices), argnums=every)(*floats)


@pytest.mark.parametrize("case", case_params())
def test_each_op_matches_torch(case: Case) -> None:
    floats, indices = split_inputs(case, draw(case))
    theirs = torch.func.grad(
        torch_loss(case, indices), argnums=tuple(range(len(floats)))
    )(*(torch.from_numpy(f) for f in floats))
    assert_matches(
        _gradients(case, [Tensor(f) for f in floats], indices), theirs
    )


@pytest.mark.parametrize("case", case_params(lambda case: case.sharded))
def test_each_op_on_split_inputs_matches_one_device(case: Case) -> None:
    # Float inputs are split over two devices; index inputs stay whole.
    floats, indices = split_inputs(case, draw(case))
    ours = _gradients(
        case, [F.transfer_to(Tensor(f), _SPLIT) for f in floats], indices
    )
    assert_matches(ours, _gradients(case, [Tensor(f) for f in floats], indices))
    for gradient in tree.leaves(ours, leaf=Tensor):
        assert gradient.mapping == _SPLIT


# These stage with static sizes only. The first set passes sizes as
# arguments, and a scatter's updates have the size of its constant indices.
_SIZES_ARE_ARGUMENTS = {
    "reshape", "broadcast_to", "broadcast_to_new_axis", "split",
    "split_one_piece", "chunk", "gather_nd_batch_dims", "scatter",
    "scatter_add", "scatter_nd", "scatter_nd_add",
}  # fmt: skip
# The rules of these need the size of an axis: a slice writes at positions,
# a concat splits at them, and a product halves its axis.
_RULE_NEEDS_AN_AXIS_SIZE = {
    "slice", "slice_strided_int", "slice_new_axis", "concat", "prod",
}  # fmt: skip
_STATIC_ONLY = _SIZES_ARE_ARGUMENTS | _RULE_NEEDS_AN_AXIS_SIZE


# Staging runs no op, so no case here needs a compile.
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in CASES
        if case.name not in _STATIC_ONLY
    ],
)
def test_each_op_stages_with_symbolic_dims(case: Case) -> None:
    # One symbol per size, so equal sizes stay equal. A size of one stays
    # static, since it broadcasts. A rule that needs an int raises here.
    floats, indices = split_inputs(case, draw(case))
    layouts = [
        TensorLayout(
            DType.float32, [d if d == 1 else f"d{d}" for d in f.shape], CPU()
        )
        for f in floats
    ]
    staged = stage(
        grad(loss(case, indices), argnums=tuple(range(len(floats))))
    )(*layouts)
    assert [(g.dtype, g.shape) for g in staged.out_layouts] == [
        (x.dtype, x.shape) for x in layouts
    ]


# A custom op with its own rules. ``_op`` is private: it makes an op of a
# function of tensors, where a user has ``F.functional`` for graph values.
@_op
def _scaled_square(x: Tensor, w: Tensor) -> Tensor:
    return x * x * w


def _scaled_square_vjp(primals: Any, out: Any, cotangent: Any) -> Any:
    x, w = primals
    return cotangent * 2.0 * x * w, cotangent * x * x


register_vjp(_scaled_square, _scaled_square_vjp)


def test_a_custom_rule_runs_under_nested_transforms() -> None:
    xs = RANDOM.uniform(0.5, 1.5, size=(4, 3)).astype(np.float32)
    w_array = RANDOM.uniform(0.5, 1.5, size=(3,)).astype(np.float32)
    x, w = Tensor(xs[0]), Tensor(w_array)

    def loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(_scaled_square(x, w), axis=None)

    assert_matches(grad(loss)(x, w), 2.0 * xs[0] * w_array)

    # An outer vjp records the ops the rule runs.
    second = grad(lambda x: F.sum(grad(loss)(x, w), axis=None))(x)
    assert_matches(second, 2.0 * w_array)


def test_the_pullback_takes_one_cotangent_per_output() -> None:
    x = Tensor(RANDOM.uniform(0.5, 1.5, size=(3,)).astype(np.float32))
    _, pullback = vjp(lambda x: (x * 2.0, x * 3.0), x)
    with pytest.raises(ValueError):
        pullback(F.ones_like(x))
    # A Python number is not differentiated.
    gradients = grad(lambda x, s: F.sum(x * s, axis=None), argnums=(0, 1))
    assert gradients(x, 2.0)[1] is None


def test_an_input_the_output_ignores_gets_a_zero() -> None:
    x = Tensor(RANDOM.uniform(0.5, 1.5, size=(3,)).astype(np.float32))
    ignored = Tensor(RANDOM.uniform(0.5, 1.5, size=(2,)).astype(np.float32))
    # The pullback returns a symbolic zero; grad instantiates it.
    _, pullback = vjp(lambda x, ignored: x * 2.0, x, ignored)
    cotangent, ignored_cotangent = pullback(F.ones_like(x))
    assert_matches(cotangent, np.full(3, 2.0, np.float32))
    assert ignored_cotangent is None
    gradient = grad(lambda x, ignored: F.sum(x, axis=None), argnums=1)
    assert_matches(gradient(x, ignored), np.zeros(2, np.float32))


def test_grad_follows_the_structure_of_its_arguments() -> None:
    x_array = RANDOM.uniform(0.5, 1.5, size=(2, 3)).astype(np.float32)
    arrays = {
        "w": RANDOM.uniform(0.5, 1.5, size=(3, 2)).astype(np.float32),
        "b": RANDOM.uniform(0.5, 1.5, size=(2,)).astype(np.float32),
    }

    def loss(params: Any, x: Tensor, *, scale: float) -> Any:
        out = (x @ params["w"] + params["b"]) * scale
        return total(out * out), {"out": out}

    def torch_loss(params: Any, x: torch.Tensor, *, scale: float) -> Any:
        out = (x @ params["w"] + params["b"]) * scale
        return (out * out).sum(), {"out": out}

    params = {name: Tensor(a) for name, a in arrays.items()}
    torch_params = {name: torch.from_numpy(a) for name, a in arrays.items()}
    x, torch_x = Tensor(x_array), torch.from_numpy(x_array)

    # A dict argument gets a dict of gradients; a keyword argument and the
    # auxiliary output are not differentiated.
    theirs, their_aux = torch.func.grad(torch_loss, has_aux=True)(
        torch_params, torch_x, scale=2.0
    )
    ours, aux = grad(loss, has_aux=True)(params, x, scale=2.0)
    assert set(ours) == {"w", "b"}
    assert_matches([ours["w"], ours["b"]], [theirs["w"], theirs["b"]])
    assert_matches(aux["out"], their_aux["out"])

    (value, aux), by_argnum = value_and_grad(
        loss, argnums=(0, 1), has_aux=True
    )(params, x, scale=2.0)
    their_x = torch.func.grad(torch_loss, argnums=1, has_aux=True)(
        torch_params, torch_x, scale=2.0
    )[0]
    assert_matches(value, torch_loss(torch_params, torch_x, scale=2.0)[0])
    assert_matches(by_argnum[0]["w"], theirs["w"])
    assert_matches(by_argnum[1], their_x)


@pytest.mark.needs_compile("the interpreter has no bf16 cast on CPU")
@pytest.mark.parametrize(
    "gather",
    [
        lambda x, i: F.gather(x, i, axis=0),
        lambda x, i: F.gather_nd(x, F.unsqueeze(i, -1)),
    ],
    ids=["gather", "gather_nd"],
)
def test_repeated_bf16_indices_sum_in_fp32(gather: Any) -> None:
    # 512 cotangent rows land on one row. Near 512, bf16 rounds away most of
    # each new term, so a bf16 running sum falls far short.
    indices = torch.zeros(512, dtype=torch.int64)
    cotangent = torch.from_numpy(
        RANDOM.uniform(0.5, 1.5, size=(512, 8)).astype(np.float32)
    ).bfloat16()
    _, pullback = vjp(
        lambda x: gather(x, Tensor(indices)),
        Tensor(torch.zeros(4, 8, dtype=torch.bfloat16)),
    )
    (ours,) = pullback(Tensor(cotangent))
    want = torch.zeros(4, 8).index_add_(0, indices, cotangent.float())
    assert_matches(F.cast(ours, DType.float32), want, rtol=1e-2)


def test_gather_nd_with_batch_dims_takes_int32_indices() -> None:
    x_array = uniform(2, 3, 4)
    indices = np.array([[[0], [2]], [[1], [1]]], np.int32)
    ours = grad(lambda x: total(F.gather_nd(x, Tensor(indices), batch_dims=1)))(
        Tensor(x_array)
    )
    want = np.zeros_like(x_array)
    np.add.at(want, (np.arange(2)[:, None], indices[..., 0]), 1.0)
    assert_matches(ours, want)


def test_matmul_of_two_vectors() -> None:
    x_array, y_array = uniform(4), uniform(4)
    ours = grad(F.matmul, argnums=(0, 1))(Tensor(x_array), Tensor(y_array))
    assert_matches(ours, (y_array, x_array))


def test_a_sum_of_a_scalar_is_differentiated() -> None:
    x = Tensor(np.float32(3.0))
    one = np.float32(1.0)
    assert_matches(grad(lambda x: F.reshape(F.sum(x, axis=None), []))(x), one)
    assert_matches(grad(lambda x: F.reshape(F.mean(x, axis=None), []))(x), one)


@pytest.mark.needs_compile("the interpreter has no bf16 cast on CPU")
def test_matmul_backward_accumulates_in_out_dtype() -> None:
    # The cotangent is float32 and the operands are bfloat16.
    x_array, w_array = uniform(2, 4), uniform(4, 3)
    x, w = (F.cast(Tensor(a), DType.bfloat16) for a in (x_array, w_array))

    def fn(x: Tensor, w: Tensor) -> Tensor:
        y = F.matmul(x, w, out_dtype=DType.float32)
        return total(y * y)

    ours = grad(fn, argnums=(0, 1))(x, w)
    assert [g.dtype for g in ours] == [DType.bfloat16, DType.bfloat16]
    theirs = torch.func.grad(
        lambda x, w: (torch.matmul(x, w) ** 2).sum(), argnums=(0, 1)
    )(torch.from_numpy(x_array), torch.from_numpy(w_array))
    assert_matches([F.cast(g, DType.float32) for g in ours], theirs, rtol=3e-2)


def test_writes_are_differentiated() -> None:
    x_array, w_array = (
        RANDOM.uniform(0.5, 1.5, size=(3,)).astype(np.float32) for _ in range(2)
    )

    def written(x: Tensor, w: Tensor) -> Tensor:
        y = x * w
        before = y * 2.0
        y[0:1] = y[1:2] * y[2:3]
        return F.sum(y + before, axis=None)

    def torch_written(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = x * w
        return (torch.cat([y[1:2] * y[2:3], y[1:]]) + 2.0 * y).sum()

    ours = grad(written, argnums=(0, 1))(Tensor(x_array), Tensor(w_array))
    theirs = torch.func.grad(torch_written, argnums=(0, 1))(
        torch.from_numpy(x_array), torch.from_numpy(w_array)
    )
    assert_matches(ours, theirs)

    # The destination of a buffer store holds the stored values afterwards.
    def stored(x: Tensor, w: Tensor) -> Tensor:
        y = x * 1.0
        F.buffer_store(y, x * w)
        return F.sum(y * y, axis=None)

    value, pullback = vjp(stored, Tensor(x_array), Tensor(w_array))
    assert_matches(
        pullback(F.ones_like(value)),
        (2.0 * x_array * w_array**2, 2.0 * x_array**2 * w_array),
    )

    # A store into an argument: the cotangent reaches the argument's value
    # from before the store.
    def doubled(x: Tensor) -> Tensor:
        F.buffer_store(x, x * 2.0)
        return x

    x = Tensor(x_array)
    doubled_x, pullback = vjp(doubled, x)
    assert_matches(pullback(Tensor(np.ones(3, np.float32))), (np.full(3, 2.0),))
    # Under vjp a write makes a new value and leaves the buffer as it was.
    assert_matches((doubled_x, x), (2.0 * x_array, x_array))

    # A value read before a store keeps its derivative.
    def read_then_stored(x: Tensor) -> Tensor:
        y = F.exp(x)
        read = y * y
        F.buffer_store(y, F.zeros_like(y))
        return F.sum(read + y, axis=None)

    assert_matches(grad(read_then_stored)(x), 2.0 * np.exp(2.0 * x_array))

    # A store must keep the destination's dtype, shape and placement.
    def stored_as_float64(x: Tensor) -> Tensor:
        F.buffer_store(x, F.cast(x, DType.float64))
        return F.sum(x, axis=None)

    with pytest.raises(ValueError, match="destination's layout"):
        grad(stored_as_float64)(x)


def test_prod_differentiates_twice_at_a_zero() -> None:
    # The gradient of a product is the product of the other elements, and
    # each of those depends on an element that is zero.
    def summed_gradient(x: Tensor) -> Tensor:
        return F.sum(grad(lambda y: total(F.prod(y, 0)))(x), axis=None)

    array = np.array([0.0, 0.0, 2.0], np.float32)
    theirs = torch.func.grad(lambda x: torch.func.grad(torch.prod)(x).sum())(
        torch.from_numpy(array)
    )
    assert_matches(grad(summed_gradient)(Tensor(array)), theirs)
