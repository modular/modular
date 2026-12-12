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

"""End-to-end tests for CPU concats of three or more inputs.

A concat lowers to one select per input past the first, and its in-place form
writes each input at an offset that sums the extents before it. Two-input
concats reach only the first select and offset, so these graphs concat 3, 4
and 10 inputs: of uneven sizes, along every axis up to rank 7, with fused
elementwise and reshape producers, over a symbolic extent, and feeding a
reduction.

Every graph is built into one `Module` at import and compiled by a single
`load_all`, since each compile has a fixed cost that dominates these small
graphs.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from fusion_utils import check_fusion, execute
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, TensorValue, ops

_MODULE = Module()
_CPU = DeviceRef.CPU()


def _cpu(dtype: DType, shape: Sequence[int | str]) -> TensorType:
    return TensorType(dtype, shape, device=_CPU)


def _graph(name: str, *types: TensorType) -> Graph:
    return Graph(name, input_types=list(types), module=_MODULE)


def _arange_inputs(shapes: list[list[int]]) -> list[np.ndarray]:
    """Returns int32 inputs that number every element of every input apart."""
    inputs = []
    start = 0
    for shape in shapes:
        size = int(np.prod(shape))
        inputs.append(
            np.arange(start, start + size, dtype=np.int32).reshape(shape)
        )
        start += size
    return inputs


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


# Standalone concats: inputs of uneven extents, then 10 equal inputs along
# every axis of a rank-3 and a rank-7 shape.
_STANDALONE: dict[str, tuple[list[list[int]], int]] = {
    "three_inputs_axis0": ([[1], [2], [3]], 0),
    "three_inputs_axis1": ([[2, 1], [2, 2], [2, 3]], 1),
    "four_inputs_axis0": ([[1], [2], [3], [4]], 0),
    "four_inputs_rank3_axis0": (
        [[5, 4, 6], [6, 4, 6], [7, 4, 6], [8, 4, 6]],
        0,
    ),
    "four_inputs_rank3_axis1": (
        [[8, 5, 6], [8, 6, 6], [8, 7, 6], [8, 8, 6]],
        1,
    ),
    "four_inputs_rank3_axis2": (
        [[8, 8, 7], [8, 8, 8], [8, 8, 9], [8, 8, 10]],
        2,
    ),
    "four_inputs_rank2_axis0": ([[4, 6], [5, 6], [6, 6], [7, 6]], 0),
    "four_inputs_rank2_axis1": ([[7, 6], [7, 7], [7, 8], [7, 9]], 1),
    **{
        f"ten_inputs_rank3_axis{axis}": ([[2, 2, 4]] * 10, axis)
        for axis in (0, 1, 2, -1)
    },
    **{
        f"ten_inputs_rank7_axis{axis}": ([[1, 2, 1, 1, 2, 1, 4]] * 10, axis)
        for axis in range(7)
    },
}
_STANDALONE_GRAPHS: dict[str, Graph] = {}

for _name, (_shapes, _axis) in _STANDALONE.items():
    with _graph(
        f"concat_{_name}", *(_cpu(DType.int32, s) for s in _shapes)
    ) as _g:
        _g.output(ops.concat([v.tensor for v in _g.inputs], axis=_axis))
    _STANDALONE_GRAPHS[_name] = _g


@pytest.mark.parametrize("name", list(_STANDALONE))
def test_concat_many_inputs(models: dict[str, Model], name: str) -> None:
    """Checks that a concat of 3 or more inputs places every input at its
    offset along the concat axis."""
    shapes, axis = _STANDALONE[name]
    inputs = _arange_inputs(shapes)
    (out,) = execute(models[_STANDALONE_GRAPHS[name].name], *inputs)
    np.testing.assert_array_equal(out, np.concatenate(inputs, axis=axis))


_FUSED_ADD_SHAPES = {"rank3": [2, 2, 4], "rank7": [1, 2, 1, 1, 2, 1, 4]}
_FUSED_ADD_GRAPHS: dict[str, Graph] = {}

for _name, _shape in _FUSED_ADD_SHAPES.items():
    with _graph(f"concat_fused_adds_{_name}", _cpu(DType.int32, _shape)) as _g:
        (_x,) = (v.tensor for v in _g.inputs)
        _g.output(ops.concat([_x + i for i in range(1, 11)], axis=0) * 4)
    _FUSED_ADD_GRAPHS[_name] = _g


@pytest.mark.parametrize("name", list(_FUSED_ADD_SHAPES))
def test_concat_of_ten_fused_adds(models: dict[str, Model], name: str) -> None:
    """Checks a concat of ten elementwise producers, each of which writes its
    result in place into its slice of the concat's output."""
    model = models[_FUSED_ADD_GRAPHS[name].name]
    check_fusion(model, r"(mgp\.buffer\.slice, ){10}Horizontal\(")
    shape = _FUSED_ADD_SHAPES[name]
    x = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    (out,) = execute(model, x)
    expected = np.concatenate([x + i for i in range(1, 11)], axis=0) * 4
    np.testing.assert_array_equal(out, expected)


with _graph(
    "concat_fused_reshapes", _cpu(DType.int32, [2, 2])
) as concat_fused_reshapes:
    (x,) = (v.tensor for v in concat_fused_reshapes.inputs)
    concat_fused_reshapes.output(
        ops.concat([(x + i).reshape([1, 2, 2]) for i in range(1, 11)], axis=0)
        * 4
    )


def test_concat_of_ten_reshaped_adds(models: dict[str, Model]) -> None:
    """Checks a concat whose ten inputs each reshape an elementwise producer
    to a new leading axis, with a consumer after the concat."""
    x = np.arange(4, dtype=np.int32).reshape(2, 2)
    (out,) = execute(models[concat_fused_reshapes.name], x)
    expected = (
        np.concatenate([(x + i)[np.newaxis] for i in range(1, 11)], axis=0) * 4
    )
    np.testing.assert_array_equal(out, expected)


with _graph(
    "concat_three_fused_inner",
    *(_cpu(DType.float32, [2, 2]) for _ in range(5)),
    _cpu(DType.float32, [2, 6]),
) as concat_three_fused_inner:
    x0, x1, y, z0, z1, s = (v.tensor for v in concat_three_fused_inner.inputs)
    concat_three_fused_inner.output(
        ops.concat([x0 + x1, y, z0 + z1], axis=1) * s
    )


def test_concat_three_inputs_fused_inner_axis(
    models: dict[str, Model],
) -> None:
    """Checks an inner-axis concat whose first and third inputs are fused
    adds and whose middle input is a graph input, with a fused consumer."""
    model = models[concat_three_fused_inner.name]
    check_fusion(model, r"^(?=.*mo\.concat)(?=.*mo\.add)(?=.*mo\.mul)")
    x0 = np.array([[1.5, 1.0], [2.5, 1.5]], dtype=np.float32)
    x1 = np.array([[-0.5, 1.0], [0.5, 2.5]], dtype=np.float32)
    y = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float32)
    z0 = np.array([[-1.0, -3.0], [1.5, -0.5]], dtype=np.float32)
    z1 = np.array([[-0.5, 1.0], [-4.0, -2.5]], dtype=np.float32)
    s = np.tile(np.array([1.0, 2.0, 3.0], dtype=np.float32), (2, 2))
    (out,) = execute(model, x0, x1, y, z0, z1, s)
    expected = np.array(
        [[1.0, 4.0, 1.5, 1.5, -3.0, -6.0], [3.0, 8.0, 7.5, 3.5, -5.0, -9.0]],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(out, expected)


def _int32_constant(values: list[int] | np.ndarray) -> TensorValue:
    return ops.constant(np.asarray(values, dtype=np.int32), DType.int32, _CPU)


with _graph(
    "concat_input_between_constants", _cpu(DType.int32, ["n"])
) as concat_input_between_constants:
    (x,) = (v.tensor for v in concat_input_between_constants.inputs)
    concat_input_between_constants.output(
        ops.concat([_int32_constant([2]), x, _int32_constant([3, 3, 3])], -1)
    )


@pytest.mark.parametrize("n", [2, 5])
def test_concat_input_between_constants(
    models: dict[str, Model], n: int
) -> None:
    """Checks a negative-axis concat of a symbolic graph input between two
    constants, whose output extent is known only at run time."""
    x = np.ones(n, dtype=np.int32)
    (out,) = execute(models[concat_input_between_constants.name], x)
    np.testing.assert_array_equal(out, [2, *([1] * n), 3, 3, 3])


with _graph(
    "concat_symbolic_producers", _cpu(DType.float32, ["n"])
) as concat_symbolic_producers:
    (x,) = (v.tensor for v in concat_symbolic_producers.inputs)
    concat_symbolic_producers.output(
        ops.concat([ops.relu(x), ops.tanh(x)], axis=0)
    )


@pytest.mark.parametrize("n", [3, 7])
def test_concat_symbolic_elementwise_producers(
    models: dict[str, Model], n: int
) -> None:
    """Checks a concat of two elementwise producers over a symbolic extent,
    where each producer writes at an offset known only at run time."""
    x = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    (out,) = execute(models[concat_symbolic_producers.name], x)
    np.testing.assert_allclose(
        out, np.concatenate([np.maximum(x, 0), np.tanh(x)]), rtol=1e-6
    )


# Concats feeding a reduction. `_B` numbers the second input apart from the
# all-ones first input.
_B = np.arange(1, 9, dtype=np.int32).reshape(2, 4)

with _graph(
    "sum_of_concat_plus", _cpu(DType.int32, [2, 4])
) as sum_of_concat_plus:
    (a,) = (v.tensor for v in sum_of_concat_plus.inputs)
    ab = ops.concat([a, _int32_constant(_B)], axis=1)
    sum_of_concat_plus.output(
        ops.sum(ab + _int32_constant(np.full((2, 8), 10)), axis=1)
    )

with _graph(
    "concat_plus_its_sum", _cpu(DType.int32, [2, 4])
) as concat_plus_its_sum:
    (a,) = (v.tensor for v in concat_plus_its_sum.inputs)
    ab = ops.concat([a, _int32_constant(_B)], axis=1)
    concat_plus_its_sum.output(ab + ops.sum(ab, axis=1))

with _graph(
    "sum_of_transposed_concat", _cpu(DType.int32, [2, 4])
) as sum_of_transposed_concat:
    (a,) = (v.tensor for v in sum_of_transposed_concat.inputs)
    ab = ops.concat([a, _int32_constant(_B)], axis=1)
    sum_of_transposed_concat.output(ops.sum(ops.transpose(ab, 0, 1), axis=1))


def test_reduction_reads_concat_beside_another_input(
    models: dict[str, Model],
) -> None:
    """Checks a reduction whose fold reads a concat and another input, so
    the concat's select stays inside the fold."""
    model = models[sum_of_concat_plus.name]
    check_fusion(model, r"mo\.concat.*mo\.reduce")
    (out,) = execute(model, np.ones((2, 4), dtype=np.int32))
    np.testing.assert_array_equal(out, [[94], [110]])


def test_concat_read_by_reduction_and_its_consumer(
    models: dict[str, Model],
) -> None:
    """Checks a concat read both by a reduction and by the elementwise step
    that adds the reduction's result back to it."""
    (out,) = execute(
        models[concat_plus_its_sum.name], np.ones((2, 4), dtype=np.int32)
    )
    np.testing.assert_array_equal(
        out,
        [
            [15, 15, 15, 15, 15, 16, 17, 18],
            [31, 31, 31, 31, 35, 36, 37, 38],
        ],
    )


def test_reduction_of_transposed_concat(models: dict[str, Model]) -> None:
    """Checks a reduction over a transposed concat."""
    (out,) = execute(
        models[sum_of_transposed_concat.name], np.ones((2, 4), dtype=np.int32)
    )
    np.testing.assert_array_equal(
        out, [[2], [2], [2], [2], [6], [8], [10], [12]]
    )
