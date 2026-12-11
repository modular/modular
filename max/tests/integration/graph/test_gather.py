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

import re
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from fusion_utils import execute, load_and_verify_fusion
from max.driver import Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from max.graph.ops import cast, gather


def test_gather_valid_indices(session: InferenceSession) -> None:
    input_shape = [3, 2]
    index_shape = [5, 1]
    axis = 0
    device_to_use = DeviceRef.from_device(session.devices[0])
    with Graph(
        "conv2d",
        input_types=[
            TensorType(DType.int64, input_shape, device=device_to_use),
            TensorType(DType.int64, index_shape, device=device_to_use),
        ],
    ) as graph:
        input, index = graph.inputs

        output = gather(input.tensor, index.tensor, axis=axis)
        graph.output(output)

    model = session.load(graph)

    inputs = torch.Tensor([[0, 1], [2, 3], [4, 5]]).to(torch.int64)
    index = torch.Tensor([[0], [1], [2], [1], [1]]).to(torch.int64)

    actual_tensor = model(
        Buffer.from_dlpack(inputs).to(model.input_devices[0]),
        Buffer.from_dlpack(index).to(model.input_devices[1]),
    )[0]
    assert isinstance(actual_tensor, Buffer)
    actual = actual_tensor.to_numpy()
    expected = torch.take_along_dim(inputs, index, dim=0).numpy()
    np.testing.assert_equal(actual.reshape(5, 2), expected)


@pytest.mark.skipif(
    accelerator_count() > 0, reason="Bounds checking only runs on CPU"
)
def test_gather_invalid_indices(session: InferenceSession) -> None:
    input_shape = [3, 2]
    index_shape = [5, 1]
    axis = 0
    device_to_use = DeviceRef.from_device(session.devices[0])
    with Graph(
        "conv2d",
        input_types=[
            TensorType(DType.int64, input_shape, device=device_to_use),
            TensorType(DType.int64, index_shape, device=device_to_use),
        ],
    ) as graph:
        input, index = graph.inputs

        output = gather(input.tensor, index.tensor, axis=axis)
        graph.output(output)

    model = session.load(graph)

    inputs = torch.Tensor([[0, 1], [2, 3], [4, 5]]).to(torch.int64)
    # Should raise an error since indices must be between [0,3).
    index = torch.Tensor([[0], [1], [2], [3], [4]]).to(torch.int64)

    with pytest.raises(ValueError):
        model(
            Buffer.from_dlpack(inputs).to(model.input_devices[0]),
            Buffer.from_dlpack(index).to(model.input_devices[1]),
        )


def _load_gather_last_axis(
    session: InferenceSession,
    data_dtype: DType,
    index_dtype: DType,
    index_shape: Sequence[int | str],
) -> Model:
    """Compiles a CPU `gather` along the last axis of a [3, 5, 17] input."""
    device = DeviceRef.CPU()
    with Graph(
        "gather_last_axis",
        input_types=[
            TensorType(data_dtype, [3, 5, 17], device=device),
            TensorType(index_dtype, index_shape, device=device),
        ],
    ) as graph:
        data, index = graph.inputs
        graph.output(gather(data.tensor, index.tensor, axis=-1))
    return session.load(graph)


def _run_gather(
    model: Model, data: np.ndarray, index: np.ndarray
) -> np.ndarray:
    result = model(
        Buffer.from_numpy(data).to(model.input_devices[0]),
        Buffer.from_numpy(index).to(model.input_devices[1]),
    )[0]
    assert isinstance(result, Buffer)
    return result.to_numpy()


@pytest.mark.parametrize("data_dtype", [DType.uint8, DType.float32])
@pytest.mark.parametrize("index_dtype", [DType.int32, DType.int64])
def test_gather_last_axis(
    session: InferenceSession, data_dtype: DType, index_dtype: DType
) -> None:
    """Gathering the last axis on CPU matches `np.take`, including negative
    indices and index counts that leave a SIMD remainder.
    """
    model = _load_gather_last_axis(session, data_dtype, index_dtype, ["n"])
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, [3, 5, 17]).astype(data_dtype.to_numpy())
    for n in [1, 7, 64, 65]:
        index = rng.integers(-17, 17, [n]).astype(index_dtype.to_numpy())
        np.testing.assert_array_equal(
            _run_gather(model, data, index), np.take(data, index, axis=-1)
        )


def test_gather_last_axis_2d_indices(session: InferenceSession) -> None:
    """Multi-dimensional indices gather along the last axis."""
    model = _load_gather_last_axis(session, DType.float32, DType.int32, [4, 33])
    rng = np.random.default_rng(0)
    data = rng.standard_normal([3, 5, 17]).astype(np.float32)
    index = rng.integers(-17, 17, [4, 33]).astype(np.int32)
    np.testing.assert_array_equal(
        _run_gather(model, data, index), np.take(data, index, axis=-1)
    )


@pytest.mark.parametrize(
    "image_shape",
    [
        # The innermost extent is below any SIMD width, so every element takes
        # the scalar path.
        [9, 71, 3],
        # Whole vectors and a remainder along the innermost axis, with the
        # uint8 index loads fused with the cast.
        [9, 5, 67],
    ],
)
def test_gather_lut_from_uint8_image(
    session: InferenceSession, image_shape: list[int]
) -> None:
    """A uint8 image indexes a float32 lookup table through a fused cast."""
    device = DeviceRef.CPU()
    with Graph(
        "gather_lut",
        input_types=[
            TensorType(DType.float32, [256], device=device),
            TensorType(DType.uint8, image_shape, device=device),
        ],
    ) as graph:
        lut, image = graph.inputs
        graph.output(
            gather(lut.tensor, cast(image.tensor, DType.int32), axis=0)
        )
    model = session.load(graph)

    rng = np.random.default_rng(1)
    lut_np = rng.standard_normal(256).astype(np.float32)
    image_np = rng.integers(0, 256, image_shape).astype(np.uint8)
    np.testing.assert_array_equal(
        _run_gather(model, lut_np, image_np), lut_np[image_np]
    )


def test_gather_last_axis_invalid_indices(session: InferenceSession) -> None:
    """An out-of-range index raises wherever it falls in a vector."""
    model = _load_gather_last_axis(session, DType.float32, DType.int64, [41])
    data = np.zeros([3, 5, 17], np.float32)
    for bad_index in [17, -18]:
        for bad_lane in [0, 3, 40]:
            index = np.arange(41, dtype=np.int64) % 17
            index[bad_lane] = bad_index
            with pytest.raises(ValueError, match="out of bounds"):
                _run_gather(model, data, index)


def test_gather_every_axis_uint32_indices(session: InferenceSession) -> None:
    """Gathering each axis of a rank-4 input on CPU, the middle axes
    included, with rank-1 and rank-3 `uint32` indices matches `np.take`.
    """
    data_shape = (4, 8, 2, 2)
    cases = [
        (axis, index_shape)
        for axis in range(len(data_shape))
        for index_shape in [(128,), (2, 5, 4)]
    ]
    device = DeviceRef.CPU()
    with Graph(
        "gather_every_axis_uint32",
        input_types=[
            TensorType(DType.float32, data_shape, device=device),
            *(
                TensorType(DType.uint32, index_shape, device=device)
                for _, index_shape in cases
            ),
        ],
    ) as graph:
        data, *indices = (v.tensor for v in graph.inputs)
        graph.output(
            *(
                gather(data, index, axis=axis)
                for (axis, _), index in zip(cases, indices, strict=True)
            )
        )
    model = session.load(graph)

    rng = np.random.default_rng(2)
    data_np = np.arange(np.prod(data_shape), dtype=np.float32).reshape(
        data_shape
    )
    indices_np = [
        rng.integers(0, data_shape[axis], index_shape).astype(np.uint32)
        for axis, index_shape in cases
    ]
    results = execute(model, data_np, *indices_np)
    for (axis, _), index, result in zip(
        cases, indices_np, results, strict=True
    ):
        np.testing.assert_array_equal(
            result, np.take(data_np, index, axis=axis)
        )


def test_gather_epilogue_with_transposed_operand(
    session: InferenceSession,
) -> None:
    """A CPU gather on each axis, with `uint32` indices, an elementwise
    prologue, and an epilogue that scales by a broadcast scalar and adds a
    transposed operand, runs as one kernel per axis and matches numpy.

    Each axis reads its own prologue: one shared by every gather would be
    materialized instead of fused.
    """
    data_shape = (3, 4, 1, 2)
    index_shape = (2, 5, 4)
    axes = range(len(data_shape))
    out_shapes = [
        (*data_shape[:axis], *index_shape, *data_shape[axis + 1 :])
        for axis in axes
    ]
    device = DeviceRef.CPU()
    data_np = np.arange(np.prod(data_shape), dtype=np.float32).reshape(
        data_shape
    )
    with Graph(
        "gather_epilogue_transposed_operand",
        input_types=[
            *(
                TensorType(DType.float32, data_shape, device=device)
                for _ in axes
            ),
            *(
                TensorType(DType.uint32, index_shape, device=device)
                for _ in axes
            ),
            *(
                TensorType(DType.float32, out_shape[::-1], device=device)
                for out_shape in out_shapes
            ),
        ],
    ) as graph:
        operands = [v.tensor for v in graph.inputs]
        zeros = operands[: len(axes)]
        indices = operands[len(axes) : 2 * len(axes)]
        addends = operands[2 * len(axes) :]
        data = ops.constant(data_np, DType.float32, device=device)
        graph.output(
            *(
                gather(zero + data, index, axis=axis) * 0.25
                + ops.permute(addend, list(reversed(range(addend.rank))))
                for axis, zero, index, addend in zip(
                    axes, zeros, indices, addends, strict=True
                )
            )
        )
    model = session.load(graph)
    fused = [
        summary
        for summary in model.kernel_summaries
        if re.search(
            r"mo\.add.*mo\.gather.*mo\.transpose.*mo\.mul.*mo\.add", summary
        )
    ]
    assert len(fused) == len(axes), model.kernel_summaries

    rng = np.random.default_rng(3)
    indices_np = [
        rng.integers(0, data_shape[axis], index_shape).astype(np.uint32)
        for axis in axes
    ]
    addends_np = [
        np.arange(np.prod(out_shape), dtype=np.float32).reshape(out_shape[::-1])
        - float(np.prod(out_shape)) / 2
        for out_shape in out_shapes
    ]
    results = execute(
        model,
        *(np.zeros(data_shape, np.float32) for _ in axes),
        *indices_np,
        *addends_np,
    )
    for axis, index, addend, result in zip(
        axes, indices_np, addends_np, results, strict=True
    ):
        np.testing.assert_array_equal(
            result, np.take(data_np, index, axis=axis) * 0.25 + addend.T
        )


def test_gather_permuted_rank5_input(session: InferenceSession) -> None:
    """A CPU gather on each axis of a permuted rank-5 `int32` input, with
    rank-1 and rank-3 `uint32` indices, matches `np.take`, and a cast to
    `int64` fuses into the gather as an epilogue that changes the output
    dtype.
    """
    input_shape = (3, 4, 2, 1, 2)
    perm = [4, 2, 3, 0, 1]
    permuted_shape = tuple(input_shape[p] for p in perm)
    cases = [
        (axis, index_shape)
        for axis in range(len(permuted_shape))
        for index_shape in [(12,), (2, 3, 4)]
    ]
    cast_index_shape = (2, 3, 4)
    device = DeviceRef.CPU()
    with Graph(
        "gather_permuted_rank5",
        input_types=[
            TensorType(DType.int32, input_shape, device=device),
            *(
                TensorType(DType.uint32, index_shape, device=device)
                for _, index_shape in cases
            ),
            TensorType(DType.uint32, cast_index_shape, device=device),
        ],
    ) as graph:
        x, *indices, cast_index = (v.tensor for v in graph.inputs)
        permuted = ops.permute(x, perm)
        graph.output(
            *(
                gather(permuted, index, axis=axis)
                for (axis, _), index in zip(cases, indices, strict=True)
            ),
            # Its own index input keeps this gather's only consumer the cast.
            cast(gather(permuted, cast_index, axis=4), DType.int64),
        )
    model = load_and_verify_fusion(
        session, graph, fused=r"mo\.gather.*mo\.cast"
    )

    rng = np.random.default_rng(4)
    x_np = np.arange(-24, 24, dtype=np.int32).reshape(input_shape)
    permuted_np = x_np.transpose(perm)
    indices_np = [
        rng.integers(0, permuted_shape[axis], index_shape).astype(np.uint32)
        for axis, index_shape in cases
    ]
    cast_index_np = rng.integers(0, permuted_shape[4], cast_index_shape).astype(
        np.uint32
    )
    *results, cast_result = execute(model, x_np, *indices_np, cast_index_np)
    for (axis, _), index, result in zip(
        cases, indices_np, results, strict=True
    ):
        np.testing.assert_array_equal(
            result, np.take(permuted_np, index, axis=axis)
        )
    assert cast_result.dtype == np.int64
    np.testing.assert_array_equal(
        cast_result, np.take(permuted_np, cast_index_np, axis=4)
    )


def test_gather_nd(session: InferenceSession) -> None:
    """`gather_nd` on CPU selects scalars and rows, with and without a batch
    dimension.
    """
    device = DeviceRef.CPU()
    with Graph(
        "gather_nd",
        input_types=[
            TensorType(DType.int64, [2, 2, 4], device=device),
            TensorType(DType.int64, [2, 2, 2], device=device),
            TensorType(DType.int64, [3], device=device),
            TensorType(DType.int64, [4, 3], device=device),
            TensorType(DType.int64, [2, 2], device=device),
            TensorType(DType.int64, [2, 1], device=device),
        ],
    ) as graph:
        data, rows, one_index, scalar_indices, batch_indices, row_indices = (
            v.tensor for v in graph.inputs
        )
        graph.output(
            ops.gather_nd(data, one_index),
            ops.gather_nd(data, scalar_indices),
            ops.gather_nd(data, batch_indices, batch_dims=1),
            ops.gather_nd(rows, row_indices, batch_dims=1),
        )
    model = session.load(graph)

    scalar, scalars, batch, batch_rows = execute(
        model,
        np.arange(16, dtype=np.int64).reshape(2, 2, 4),
        np.arange(8, dtype=np.int64).reshape(2, 2, 2),
        np.array([0, 0, 0], np.int64),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 1, 3]], np.int64),
        np.zeros([2, 2], np.int64),
        np.array([[1], [0]], np.int64),
    )
    np.testing.assert_array_equal(scalar, np.array(0, np.int64))
    np.testing.assert_array_equal(scalars, [0, 1, 6, 15])
    np.testing.assert_array_equal(batch, [0, 8])
    np.testing.assert_array_equal(batch_rows, [[2, 3], [4, 5]])
