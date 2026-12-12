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
"""Executes slices and broadcasts whose output dims come from a shape function.

Each output dim here is a new symbol, so the compiler binds it at run time
from the op's shape function: `mo.slice` with negative steps and with bounds
out of range of the input, a slice whose stop is a tensor, `mo.broadcast_to`
with a shape tensor, `mo.broadcast_shape`, and `mo.transpose` and `mo.split`
whose permutation and split sizes are graph inputs. Every graph runs on the
CPU and is compiled by one `load_all`.
"""

from __future__ import annotations

import numpy as np
import pytest
import run_time_ops
from fusion_utils import execute
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, ops

_MODULE = Module()


def _cpu(dtype: DType, shape: list[int | str]) -> TensorType:
    return TensorType(dtype, shape, device=DeviceRef.CPU())


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


# (input shape, one (start, stop, step) per axis). Python rejects most of these
# bounds when the output dims are static, so each output dim is symbolic.
_SLICES = [
    ((3, 5), ((1, 3, 1), (0, 5, 2))),
    ((15,), ((0, 15, 5),)),
    ((15,), ((-5, -1, 1),)),
    ((3, 5), ((-2, -1, 1), (-4, -1, 2))),
    ((5, 3), ((-1, 0, -2), (-1, 0, -1))),
    # Starts past the end of a negative-step axis.
    ((3, 5), ((3, -2, -1), (5, -3, -1))),
    # A stop past the end, and a start before the beginning.
    ((3, 3), ((1, 5, 1), (-5, -1, 1))),
]

with Graph(
    "slice_bounds",
    input_types=[_cpu(DType.float32, list(shape)) for shape, _ in _SLICES],
    module=_MODULE,
) as slice_bounds:
    slice_bounds.output(
        *(
            ops.slice_tensor(
                x.tensor,
                [
                    (slice(*bounds), f"case{case}_axis{axis}")
                    for axis, bounds in enumerate(per_axis)
                ],
            )
            for case, (x, (_, per_axis)) in enumerate(
                zip(slice_bounds.inputs, _SLICES, strict=True)
            )
        )
    )


def test_slice_bounds(models: dict[str, Model]) -> None:
    """Checks that negative steps walk the input backwards and that bounds
    out of range of the input are clamped as in NumPy.
    """
    inputs = [
        np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        for shape, _ in _SLICES
    ]
    results = execute(models[slice_bounds.name], *inputs)
    for x, result, (_, per_axis) in zip(inputs, results, _SLICES, strict=True):
        expected = x[tuple(slice(*bounds) for bounds in per_axis)]
        np.testing.assert_array_equal(result, expected, err_msg=str(per_axis))


with Graph(
    "slice_tensor_stop", input_types=[_cpu(DType.int64, [])], module=_MODULE
) as slice_tensor_stop:
    (stop,) = (v.tensor for v in slice_tensor_stop.inputs)
    values = ops.constant(
        np.array([1, 2, 3, 4, 5], dtype=np.float32),
        DType.float32,
        device=DeviceRef.CPU(),
    )
    slice_tensor_stop.output(ops.slice_tensor(values, [(slice(1, stop), "d")]))


@pytest.mark.parametrize("stop", [4, 5])
def test_slice_tensor_stop(models: dict[str, Model], stop: int) -> None:
    """Checks a slice whose stop is only known when the graph runs."""
    (result,) = execute(
        models[slice_tensor_stop.name], np.array(stop, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        result, np.array([1, 2, 3, 4, 5], dtype=np.float32)[1:stop]
    )


with Graph(
    "broadcast_to_shape_tensor",
    input_types=[
        _cpu(DType.float32, ["a", "b"]),
        _cpu(DType.int64, [3]),
        _cpu(DType.float32, [3]),
    ],
    module=_MODULE,
) as broadcast_to_shape_tensor:
    x, shape_int64, row = (v.tensor for v in broadcast_to_shape_tensor.inputs)
    shape_int32 = ops.constant(
        np.array([2, 2, 2], dtype=np.int32), DType.int32, DeviceRef.CPU()
    )
    shape_rank_2 = ops.constant(
        np.array([2, 3], dtype=np.int64), DType.int64, DeviceRef.CPU()
    )
    broadcast_to_shape_tensor.output(
        ops.broadcast_to(x, shape_int64, out_dims=["i0", "i1", "i2"]),
        ops.broadcast_to(x, shape_int32, out_dims=["j0", "j1", "j2"]),
        # A static result type with a shape tensor still lowers to
        # `mo.broadcast_to`, not `mo.static.broadcast_to`.
        ops.broadcast_to(row, shape_rank_2, out_dims=[2, 3]),
    )


@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 2, 4)])
def test_broadcast_to_shape_tensor(
    models: dict[str, Model], shape: tuple[int, int, int]
) -> None:
    """Checks `mo.broadcast_to` with an int64 shape that is a graph input, an
    int32 constant shape, and a rank-expanding constant shape.
    """
    x = np.array([[1], [2]], dtype=np.float32)
    row = np.array([1, 2, 3], dtype=np.float32)
    by_int64, by_int32, by_rank_2 = execute(
        models[broadcast_to_shape_tensor.name],
        x,
        np.array(shape, dtype=np.int64),
        row,
    )
    np.testing.assert_array_equal(by_int64, np.broadcast_to(x, shape))
    np.testing.assert_array_equal(by_int32, np.broadcast_to(x, (2, 2, 2)))
    np.testing.assert_array_equal(by_rank_2, np.broadcast_to(row, (2, 3)))


with Graph(
    "broadcast_shape",
    input_types=[
        _cpu(DType.int64, [2]),
        _cpu(DType.int64, [1]),
        _cpu(DType.int32, [4]),
        _cpu(DType.int32, [2]),
    ],
    module=_MODULE,
) as broadcast_shape:
    shape_2, shape_1, shape_4, shape_2_int32 = (
        v.tensor for v in broadcast_shape.inputs
    )
    broadcast_shape.output(
        run_time_ops.broadcast_shape(shape_2, shape_1),
        run_time_ops.broadcast_shape(shape_1, shape_2),
        run_time_ops.broadcast_shape(shape_4, shape_2_int32),
    )


def test_broadcast_shape(models: dict[str, Model]) -> None:
    """Checks `mo.broadcast_shape` on run-time shapes of different ranks, in
    both operand orders, and on int32 shapes.
    """
    different_ranks, commuted, int32 = execute(
        models[broadcast_shape.name],
        np.array([2, 1], dtype=np.int64),
        np.array([3], dtype=np.int64),
        np.array([2, 1, 1, 1], dtype=np.int32),
        np.array([1, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(different_ranks, [2, 3])
    np.testing.assert_array_equal(commuted, [2, 3])
    np.testing.assert_array_equal(int32, [2, 1, 1, 3])
    assert int32.dtype == np.int32


_TRANSPOSE_DIMS = ["transposed0", "transposed1", "transposed2", "transposed3"]

with Graph(
    "run_time_transpose",
    input_types=[
        _cpu(DType.float32, ["t0", "t1", "t2", "t3"]),
        _cpu(DType.int32, [4]),
    ],
    module=_MODULE,
) as run_time_transpose:
    x, perm = (v.tensor for v in run_time_transpose.inputs)
    run_time_transpose.output(run_time_ops.transpose(x, perm, _TRANSPOSE_DIMS))


@pytest.mark.parametrize("perm", [(3, 1, 0, 2), (0, 2, 3, 1)], ids=str)
def test_run_time_transpose(
    models: dict[str, Model], perm: tuple[int, ...]
) -> None:
    """Checks a transpose whose permutation is a graph input, which
    `ops.transpose` and `ops.permute` take only as ints."""
    x = np.random.default_rng(0).uniform(-2.0, 2.0, (4, 2, 1, 6))
    x = x.astype(np.float32)
    (out,) = execute(
        models[run_time_transpose.name], x, np.array(perm, dtype=np.int32)
    )
    np.testing.assert_array_equal(out, np.transpose(x, perm))


_SPLIT_OUTPUTS = 6

with Graph(
    "run_time_split",
    input_types=[
        _cpu(DType.int32, ["s0", "s1", "s2"]),
        _cpu(DType.int32, [_SPLIT_OUTPUTS]),
    ],
    module=_MODULE,
) as run_time_split:
    x, sizes = (v.tensor for v in run_time_split.inputs)
    run_time_split.output(
        *run_time_ops.split(
            x,
            sizes,
            axis=0,
            out_dims=[
                [f"split{i}_{axis}" for axis in range(3)]
                for i in range(_SPLIT_OUTPUTS)
            ],
        )
    )


@pytest.mark.parametrize(
    "sizes", [(1, 4, 2, 1, 9, 3), (3, 3, 3, 3, 3, 5)], ids=str
)
def test_run_time_split(
    models: dict[str, Model], sizes: tuple[int, ...]
) -> None:
    """Checks a split whose sizes are a graph input, which `ops.split` takes
    only as ints."""
    x = np.random.default_rng(0).integers(-128, 128, (20, 12, 12))
    x = x.astype(np.int32)
    outs = execute(
        models[run_time_split.name], x, np.array(sizes, dtype=np.int32)
    )
    expected = np.split(x, np.cumsum(sizes)[:-1], axis=0)
    assert len(outs) == len(expected)
    for out, part in zip(outs, expected, strict=True):
        np.testing.assert_array_equal(out, part)
