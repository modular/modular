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
"""The ops the transform tests check, each written for MAX and for torch."""

from __future__ import annotations

import dataclasses
import re
import zlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch
from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.tensor import Tensor


@dataclasses.dataclass(frozen=True)
class Case:
    """One op, written once for MAX and once for torch.

    Args:
        name: The test id.
        fn: The op applied to MAX tensors: the float inputs, then the index
            inputs.
        torch_fn: The same computation on torch tensors.
        shapes: The shape of each float input, drawn from [0.5, 1.5).
        indices: A generator of each index input, valid for the op.
        sharded: Whether to also check the VJP with every float input
            sharded on axis 0 of a 2-device mesh.
    """

    name: str
    fn: Callable[..., Any]
    torch_fn: Callable[..., Any]
    shapes: Sequence[tuple[int, ...]]
    indices: Sequence[Callable[[np.random.Generator], npt.NDArray[Any]]] = ()
    sharded: bool = True


_BAND = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], np.float32)


def _unique_columns(rng: np.random.Generator) -> npt.NDArray[Any]:
    return np.stack([rng.permutation(4)[:2] for _ in range(2)])


CASES = [
    # Elementwise, the ops the transforms themselves apply.
    Case("exp", F.exp, torch.exp, [(2, 3)]),
    Case(
        "cast",
        lambda x: F.cast(x, DType.float64),
        lambda x: x.double(),
        [(2, 3)],
    ),
    Case("add", F.add, torch.add, [(2, 3), (3,)], sharded=False),
    Case("mul", F.mul, torch.mul, [(2, 3), (2, 1)]),
    Case(
        "where",
        lambda x, y: F.where(F.greater(x, 1.0), x, y),
        lambda x, y: torch.where(x > 1.0, x, y),
        [(2, 3), (2, 3)],
    ),
    Case("matmul", F.matmul, torch.matmul, [(2, 4), (4, 2)]),
    Case("matmul_vector_lhs", F.matmul, torch.matmul, [(4,), (4, 2)]),
    Case("matmul_vector_rhs", F.matmul, torch.matmul, [(2, 4), (4,)]),
    Case("matmul_batched_lhs", F.matmul, torch.matmul, [(2, 3, 4), (4, 2)]),
    # Math a model needs.
    Case("sub", F.sub, torch.sub, [(2, 3), (3,)], sharded=False),
    Case("negate", F.negate, torch.negative, [(2, 3)]),
    Case("div", F.div, torch.div, [(2, 3), (2, 1)]),
    Case("log", F.log, torch.log, [(2, 3)]),
    Case("sqrt", F.sqrt, torch.sqrt, [(2, 3)]),
    Case("rsqrt", F.rsqrt, torch.rsqrt, [(2, 3)]),
    Case(
        "tanh",
        lambda x: F.tanh(F.sub(x, 1.0)),
        lambda x: torch.tanh(x - 1.0),
        [(2, 3)],
    ),
    Case(
        "relu",
        lambda x: F.relu(F.sub(x, 1.0)),
        lambda x: torch.relu(x - 1.0),
        [(2, 3)],
    ),
    # Reductions and scans.
    Case(
        "sum",
        lambda x: F.sum(x, axis=-1),
        lambda x: torch.sum(x, -1, keepdim=True),
        [(2, 3)],
    ),
    Case(
        "mean",
        lambda x: F.mean(x, axis=-1),
        lambda x: torch.mean(x, -1, keepdim=True),
        [(2, 3)],
    ),
    Case(
        "max",
        lambda x: F.max(x, axis=1),
        lambda x: torch.amax(x, 1, keepdim=True),
        [(2, 3)],
    ),
    Case(
        "cumsum",
        lambda x: F.cumsum(x, axis=1),
        lambda x: torch.cumsum(x, 1),
        [(2, 3)],
    ),
    Case(
        "cumsum_reverse_exclusive",
        lambda x: F.cumsum(x, axis=1, exclusive=True, reverse=True),
        lambda x: x.flip(1).cumsum(1).flip(1) - x,
        [(2, 3)],
    ),
    # Shape ops.
    Case(
        "transpose",
        lambda x: F.transpose(x, -1, 0),
        lambda x: torch.transpose(x, -1, 0),
        [(2, 3, 4)],
    ),
    Case(
        "permute",
        lambda x: F.permute(x, [2, 0, 1]),
        lambda x: x.permute(2, 0, 1),
        [(2, 3, 4)],
    ),
    Case(
        "reshape",
        lambda x: F.reshape(x, [-1, 3]),
        lambda x: x.reshape(-1, 3),
        [(2, 6)],
        sharded=False,
    ),
    Case(
        "flatten",
        lambda x: F.flatten(x, 1, 2),
        lambda x: torch.flatten(x, 1, 2),
        [(2, 3, 4)],
    ),
    Case(
        "flatten_all",
        F.flatten,
        torch.flatten,
        [(2, 3)],
        sharded=False,
    ),
    Case(
        "rebind",
        lambda x: F.rebind(x, [2, 3]),
        lambda x: x,
        [(2, 3)],
    ),
    Case(
        "unsqueeze",
        lambda x: F.unsqueeze(x, -1),
        lambda x: x.unsqueeze(-1),
        [(2, 3)],
    ),
    Case(
        "squeeze",
        lambda x: F.squeeze(x, -2),
        lambda x: x.squeeze(-2),
        [(2, 1, 3)],
    ),
    Case(
        "broadcast_to",
        lambda x: F.broadcast_to(x, [2, 3]),
        lambda x: x.expand(2, 3),
        [(2, 1)],
    ),
    Case(
        "broadcast_to_new_axis",
        lambda x: F.broadcast_to(x, [2, 3]),
        lambda x: x.expand(2, 3),
        [(3,)],
        sharded=False,
    ),
    Case(
        "tile",
        lambda x: F.tile(x, [2, 3]),
        lambda x: x.repeat(2, 3),
        [(2, 3)],
    ),
    Case(
        "pad",
        lambda x: F.pad(x, [1, 0, 0, 2], value=2.0),
        lambda x: torch.nn.functional.pad(x, (0, 2, 1, 0), value=2.0),
        [(2, 3)],
    ),
    Case(
        "slice",
        lambda x: F.slice_tensor(x, [slice(0, 2), slice(1, None)]),
        lambda x: x[0:2, 1:],
        [(4, 4)],
    ),
    Case(
        "slice_strided_int",
        lambda x: F.slice_tensor(x, [slice(None, None, 2), 1]),
        lambda x: x[::2, 1],
        [(4, 3)],
    ),
    Case(
        "slice_new_axis",
        lambda x: F.slice_tensor(x, [..., None, slice(1, 3)]),
        lambda x: x[..., None, 1:3],
        [(4, 4)],
    ),
    Case(
        "slice_ellipsis",
        lambda x: F.slice_tensor(x, [..., 0]),
        lambda x: x[..., 0],
        [(2, 3, 4)],
    ),
    Case(
        "band_part",
        lambda x: F.band_part(x, 1, 1),
        lambda x: x * torch.from_numpy(_BAND),
        [(3, 3)],
        sharded=False,
    ),
    Case(
        "band_part_exclude",
        lambda x: F.band_part(x, 1, 1, exclude=True),
        lambda x: x * (1 - torch.from_numpy(_BAND)),
        [(3, 3)],
        sharded=False,
    ),
    Case(
        "concat",
        lambda x, y: F.concat([x, y], axis=1),
        lambda x, y: torch.cat([x, y], 1),
        [(2, 3), (2, 2)],
    ),
    Case(
        "stack",
        lambda x, y: F.stack([x, y], axis=-1),
        lambda x, y: torch.stack([x, y], -1),
        [(2, 3), (2, 3)],
    ),
    Case(
        "split",
        lambda x: F.split(x, [1, 2], axis=1),
        lambda x: torch.split(x, [1, 2], 1),
        [(2, 3)],
    ),
    Case(
        "split_one_piece",
        lambda x: F.split(x, [1, 2], axis=1)[1],
        lambda x: torch.split(x, [1, 2], 1)[1],
        [(2, 3)],
    ),
    Case(
        "chunk",
        lambda x: F.chunk(x, 2, axis=1),
        lambda x: torch.chunk(x, 2, 1),
        [(2, 4)],
    ),
    # Gathers and scatters.
    Case(
        "gather",
        lambda x, i: F.gather(x, i, axis=0),
        lambda x, i: torch.index_select(x, 0, i),
        [(4, 3)],
        [lambda rng: rng.integers(0, 4, (3,))],
    ),
    Case(
        "gather_matrix_indices",
        lambda x, i: F.gather(x, i, axis=1),
        lambda x, i: x[:, i],
        [(2, 4)],
        [lambda rng: rng.integers(0, 4, (2, 2))],
    ),
    Case(
        "gather_nd",
        lambda x, i: F.gather_nd(x, i),
        lambda x, i: x[i[:, 0], i[:, 1]],
        [(3, 4)],
        [
            lambda rng: np.stack(
                [rng.integers(0, 3, 2), rng.integers(0, 4, 2)], -1
            )
        ],
        sharded=False,
    ),
    Case(
        "gather_nd_rows",
        lambda x, i: F.gather_nd(x, i),
        lambda x, i: x[i[:, 0]],
        [(4, 3)],
        [lambda rng: rng.integers(0, 4, (2, 1))],
    ),
    Case(
        "gather_nd_batch_dims",
        lambda x, i: F.gather_nd(x, i, batch_dims=1),
        lambda x, i: x[torch.arange(2)[:, None], i[..., 0]],
        [(2, 3, 4)],
        [lambda rng: rng.integers(0, 3, (2, 2, 1))],
    ),
    Case(
        "scatter",
        lambda x, u, i: F.scatter(x, u, i, axis=1),
        lambda x, u, i: torch.scatter(x, 1, i, u),
        [(2, 4), (2, 2)],
        [_unique_columns],
    ),
    Case(
        "scatter_add",
        lambda x, u, i: F.scatter_add(x, u, i, axis=1),
        lambda x, u, i: torch.scatter_add(x, 1, i, u),
        [(2, 4), (2, 2)],
        [lambda rng: rng.integers(0, 4, (2, 2))],
    ),
    Case(
        "scatter_nd",
        lambda x, u, i: F.scatter_nd(x, u, i),
        lambda x, u, i: x.index_put((i[:, 0],), u),
        [(4, 3), (2, 3)],
        [lambda rng: rng.permutation(4)[:2, None]],
    ),
    Case(
        "scatter_nd_add",
        lambda x, u, i: F.scatter_nd_add(x, u, i),
        lambda x, u, i: x.index_put((i[:, 0], i[:, 1]), u, accumulate=True),
        [(4, 3), (2,)],
        [
            lambda rng: np.stack(
                [rng.integers(0, 4, 2), rng.integers(0, 3, 2)], -1
            )
        ],
    ),
    # Activations and elementwise math.
    Case("sigmoid", F.sigmoid, torch.sigmoid, [(2, 3)]),
    Case("silu", F.silu, torch.nn.functional.silu, [(2, 3)]),
    Case("gelu", F.gelu, torch.nn.functional.gelu, [(2, 3)]),
    Case(
        "gelu_tanh",
        lambda x: F.gelu(x, approximate="tanh"),
        lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
        [(2, 3)],
    ),
    Case(
        "gelu_quick",
        lambda x: F.gelu(x, approximate="quick"),
        lambda x: x * torch.sigmoid(1.702 * x),
        [(2, 3)],
    ),
    Case("sin", F.sin, torch.sin, [(2, 3)]),
    Case("cos", F.cos, torch.cos, [(2, 3)]),
    Case("erf", F.erf, torch.erf, [(2, 3)]),
    Case("log1p", F.log1p, torch.log1p, [(2, 3)]),
    Case(
        "abs",
        lambda x: F.abs(F.sub(x, 1.0)),
        lambda x: torch.abs(x - 1.0),
        [(2, 3)],
    ),
    Case(
        "atanh",
        lambda x: F.atanh(F.sub(x, 1.0)),
        lambda x: torch.atanh(x - 1.0),
        [(2, 3)],
    ),
    Case("floor", F.floor, torch.floor, [(2, 3)]),
    Case("pow", F.pow, torch.pow, [(2, 3), (2, 3)]),
    Case("pow_number_base", lambda x: 2.0**x, lambda x: 2.0**x, [(2, 3)]),
    Case("mod", F.mod, torch.remainder, [(2, 3), (2, 3)]),
    Case("maximum", F.elementwise_max, torch.maximum, [(2, 3), (2, 3)]),
    Case("minimum", F.elementwise_min, torch.minimum, [(2, 3), (2, 3)]),
    # Reductions over an axis.
    Case(
        "min",
        lambda x: F.min(x, axis=-1),
        lambda x: torch.amin(x, -1, keepdim=True),
        [(2, 3)],
    ),
    Case(
        "prod",
        lambda x: F.prod(x, axis=1),
        lambda x: torch.prod(x, 1, keepdim=True),
        [(2, 3)],
    ),
    Case(
        "repeat_interleave",
        lambda x: F.repeat_interleave(x, 2, axis=1),
        lambda x: torch.repeat_interleave(x, 2, 1),
        [(2, 3)],
    ),
    Case(
        "softmax",
        lambda x: F.softmax(x, -1),
        lambda x: torch.softmax(x, -1),
        [(2, 3)],
    ),
    Case(
        "logsoftmax",
        lambda x: F.logsoftmax(x, -1),
        lambda x: torch.log_softmax(x, -1),
        [(2, 3)],
    ),
    # Selection: the derivative goes back to the elements selected.
    Case(
        "top_k",
        lambda x: F.top_k(x, 2, -1)[0],
        lambda x: torch.topk(x, 2, -1).values,
        [(2, 4)],
    ),
    Case(
        "bottom_k",
        lambda x: F.bottom_k(x, 2, -1)[0],
        lambda x: torch.topk(x, 2, -1, largest=False).values,
        [(2, 4)],
    ),
]


RANDOM = np.random.default_rng(0)


def draw(case: Case) -> list[npt.NDArray[Any]]:
    """Returns one example's inputs: the float inputs, then the index inputs."""
    # Seeded by the case, so its inputs do not depend on which tests ran.
    rng = np.random.default_rng(zlib.crc32(case.name.encode()))
    floats = [
        rng.uniform(0.5, 1.5, size=s).astype(np.float32) for s in case.shapes
    ]
    return floats + [make(rng).astype(np.int64) for make in case.indices]


def to_numpy(value: Any) -> Any:
    if isinstance(value, Tensor):
        if value.is_distributed:
            value = F.transfer_to(value, CPU())
        return value.to_numpy()
    if isinstance(value, torch.Tensor):
        return value.detach().numpy()
    return value


# The cases that need a compile, and why. They run after a merge.
_COMPILED = {"repeat_interleave": "the interpreter does not run this custom op"}


def case_params(keep: Callable[[Case], bool] = lambda case: True) -> list[Any]:
    return [
        pytest.param(
            case,
            id=case.name,
            marks=[pytest.mark.needs_compile(_COMPILED[case.name])]
            if case.name in _COMPILED
            else [],
        )
        for case in CASES
        if keep(case)
    ]


def split_inputs(
    case: Case, arrays: Sequence[npt.NDArray[Any]]
) -> tuple[list[npt.NDArray[Any]], list[npt.NDArray[Any]]]:
    return list(arrays[: len(case.shapes)]), list(arrays[len(case.shapes) :])


def uniform(*shape: int) -> npt.NDArray[np.float32]:
    return RANDOM.uniform(0.5, 1.5, size=shape).astype(np.float32)


def total(value: Tensor) -> Tensor:
    """Returns the sum of all elements of ``value``, as a scalar."""
    return F.reshape(F.sum(value, axis=None), [])


def outputs(case: Case, indices: Sequence[Any]) -> Callable[..., list[Tensor]]:
    """Returns ``case.fn`` from its float inputs to its float outputs."""
    given = [Tensor(i) for i in indices]

    def fn(*floats: Tensor) -> list[Tensor]:
        results = tree.leaves(case.fn(*floats, *given))
        return [o for o in results if o.dtype.is_float()]

    return fn


def loss(case: Case, indices: Sequence[Any]) -> Callable[..., Tensor]:
    """Returns the sum of the squares of the float outputs, in float32."""
    float_outputs = outputs(case, indices)

    def fn(*floats: Tensor) -> Tensor:
        parts = [
            total(F.cast(o * o, DType.float32)) for o in float_outputs(*floats)
        ]
        return sum(parts[1:], parts[0])

    return fn


def torch_loss(
    case: Case, indices: Sequence[Any]
) -> Callable[..., torch.Tensor]:
    """Returns :func:`loss` of ``case``, computed with torch."""
    given = [torch.from_numpy(i) for i in indices]

    def fn(*floats: torch.Tensor) -> torch.Tensor:
        results = tree.leaves(case.torch_fn(*floats, *given))
        parts = [
            (o * o).float().sum() for o in results if o.is_floating_point()
        ]
        return sum(parts[1:], parts[0])

    return fn


def subgraph_calls(staged: object, symbol: str) -> int:
    return len(re.findall(rf"mo\.call @{symbol}\b", str(staged)))


def assert_matches(ours: Any, theirs: Any, rtol: float = 1e-3) -> None:
    """Asserts two trees hold the same values, leaf by leaf.

    A MAX reduction keeps a size-one axis that torch drops, so leaves of one
    size are compared in the reference's shape. ``None`` in ``ours`` is a
    symbolic zero.
    """
    ours_leaves = [to_numpy(v) for v in tree.leaves(ours)]
    theirs_leaves = [to_numpy(v) for v in tree.leaves(theirs)]
    assert len(ours_leaves) == len(theirs_leaves)
    for got, want in zip(ours_leaves, theirs_leaves, strict=True):
        want = np.asarray(want, dtype=np.float64)
        if got is None:
            assert not want.any()
            continue
        got = np.asarray(got, dtype=np.float64)
        assert got.size == want.size, (got.shape, want.shape)
        np.testing.assert_allclose(
            got.reshape(want.shape), want, rtol=rtol, atol=1e-4
        )
