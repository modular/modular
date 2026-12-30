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

from typing import cast

import numpy as np
import pytest
import torch
from max._core.dialects import kgen, mo
from max.driver import Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

device_ref = DeviceRef.GPU() if accelerator_count() > 0 else DeviceRef.CPU()

_DEVICES = [
    DeviceRef.CPU(),
    pytest.param(
        DeviceRef.GPU(),
        marks=pytest.mark.skipif(accelerator_count() == 0, reason="no GPU"),
    ),
]


@pytest.mark.parametrize(
    ("input_shape", "k", "axis"),
    [
        ((5,), 3, -1),
        ((4, 3), 2, 0),
        ((2, 3, 4), 1, 1),
        ((6,), 5, 0),
        ((3, 5), 4, -1),
    ],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_top_k_execution(
    session: InferenceSession,
    device: DeviceRef,
    input_shape: tuple[int, ...],
    k: int,
    axis: int,
) -> None:
    """Tests end-to-end top_k lowering and execution against torch.topk."""

    if device.is_gpu() and axis != -1:
        pytest.skip("Only -1 axis supported on GPU")

    graph = Graph(
        "top_k_test",
        forward=lambda x: ops.top_k(x, k=k, axis=axis),
        input_types=[
            TensorType(DType.float32, shape=input_shape, device=device)
        ],
    )

    # Compile and execute the graph.
    model = session.load(graph)

    # Generate random input data.
    np_input = np.random.randn(*input_shape).astype(np.float32)
    torch_input = torch.from_numpy(np_input)

    # Execute MAX model.
    max_values, max_indices = model.execute(
        Buffer.from_numpy(np_input).to(model.input_devices[0])
    )

    # Get torch reference results.
    torch_values, torch_indices = torch.topk(
        torch_input,
        k=k,
        dim=axis,
        sorted=True,
        largest=True,  # MAX currently implements largest=True semantics.
    )

    # Verify values match.
    np.testing.assert_allclose(
        cast(Buffer, max_values).to_numpy(), torch_values.numpy(), rtol=1e-5
    )

    # For indices verification, check that gathered values match.
    # This handles potential index ordering differences when sorted=False
    # (once this test supports that).
    np.testing.assert_array_equal(
        np.take_along_axis(
            np_input, cast(Buffer, max_indices).to_numpy(), axis=axis
        ),
        np.take_along_axis(np_input, torch_indices.numpy(), axis=axis),
    )


def test_top_k_invalid_k(session: InferenceSession) -> None:
    """Verifies error when k exceeds dimension size along axis."""
    input_shape = (3,)
    # Larger than dimension size 3.
    invalid_k = 4
    axis = 0

    graph = Graph(
        "top_k_invalid_test",
        forward=lambda x: ops.top_k(x, k=invalid_k, axis=axis),
        input_types=[
            # Circumvent static checks with a symbolic dim to make sure the
            # runtime checks fire.
            TensorType(DType.float32, shape=("dim",), device=device_ref)
        ],
    )

    # Compile and init the graph.
    model = session.load(graph)

    with pytest.raises(
        ValueError,
        match=r"k value exceeds dimension size along specified axis",
    ):
        model.execute(
            Buffer.from_numpy(np.ones(input_shape, dtype=np.float32)).to(
                model.input_devices[0]
            )
        )


def test_top_k_and_bottom_k_cpu(session: InferenceSession) -> None:
    """`top_k` and `bottom_k` on CPU select the sorted extremes of each row
    and their indices.
    """
    device = DeviceRef.CPU()
    with Graph(
        "top_k_and_bottom_k",
        input_types=[TensorType(DType.int64, [5, 5], device=device)],
    ) as graph:
        x = graph.inputs[0].tensor
        graph.output(*ops.top_k(x, k=3, axis=1), *ops.bottom_k(x, k=3, axis=1))
    model = session.load(graph)

    x_np = np.arange(25, dtype=np.int64).reshape(5, 5)
    top_values, top_indices, bottom_values, bottom_indices = (
        cast(Buffer, result).to_numpy()
        for result in model.execute(
            Buffer.from_numpy(x_np).to(model.input_devices[0])
        )
    )
    np.testing.assert_array_equal(top_values, x_np[:, [4, 3, 2]])
    np.testing.assert_array_equal(top_indices, np.tile([4, 3, 2], (5, 1)))
    np.testing.assert_array_equal(bottom_values, x_np[:, [0, 1, 2]])
    np.testing.assert_array_equal(bottom_indices, np.tile([0, 1, 2], (5, 1)))


def test_top_k_symbolic_dims_cpu(session: InferenceSession) -> None:
    """`top_k` on CPU over an input whose dims are both symbolic reads its
    extents at run time.
    """
    device = DeviceRef.CPU()
    graph = Graph(
        "top_k_symbolic_dims",
        forward=lambda x: ops.top_k(x, k=1, axis=-1),
        input_types=[TensorType(DType.int64, ["d0", "d1"], device=device)],
    )
    model = session.load(graph)

    for x_np, expected_values, expected_indices in [
        (np.ones([1, 1], np.int64), [[1]], [[0]]),
        (
            np.arange(12, dtype=np.int64).reshape(3, 4),
            [[3], [7], [11]],
            [[3]] * 3,
        ),
    ]:
        values, indices = model.execute(
            Buffer.from_numpy(x_np).to(model.input_devices[0])
        )
        np.testing.assert_array_equal(
            cast(Buffer, values).to_numpy(), expected_values
        )
        np.testing.assert_array_equal(
            cast(Buffer, indices).to_numpy(), expected_indices
        )


def test_top_k_runtime_k_cpu(session: InferenceSession) -> None:
    """`mo.top_k` on CPU reads `k` from a run-time scalar, so one loaded
    model selects a different number of values on each run.

    `ops.top_k` takes only an int `k`, so the graph builds `mo.top_k`
    directly to feed it a graph input.
    """
    device = DeviceRef.CPU()
    selected = TensorType(DType.int64, ["d0", "k"], device)
    with Graph(
        "top_k_runtime_k",
        input_types=[
            TensorType(DType.int64, ["d0", "d1"], device),
            TensorType(DType.int64, [], device),
        ],
    ) as graph:
        x, k = (v.tensor for v in graph.inputs)
        values, indices = Graph.current._add_op_generated(
            mo.TopKOp,
            selected,
            selected,
            x,
            k,
            ops.constant(1, DType.int64, device),
            ops.constant(True, DType.bool, device),
            kgen.ParamDeclArrayAttr([]),
        )
        graph.output(values.tensor, indices.tensor)
    model = session.load(graph)

    rows = np.array([[3, 1, 4, 0], [5, 9, 2, 6]], np.int64)
    for x_np, k_np, expected_values, expected_indices in [
        (np.ones([1, 1], np.int64), 1, [[1]], [[0]]),
        (rows, 2, [[4, 3], [9, 6]], [[2, 0], [1, 3]]),
        (rows, 4, [[4, 3, 1, 0], [9, 6, 5, 2]], [[2, 0, 1, 3], [1, 3, 0, 2]]),
    ]:
        values_out, indices_out = model.execute(
            Buffer.from_numpy(x_np), Buffer.from_numpy(np.array(k_np, np.int64))
        )
        assert isinstance(values_out, Buffer)
        assert isinstance(indices_out, Buffer)
        np.testing.assert_array_equal(values_out.to_numpy(), expected_values)
        np.testing.assert_array_equal(indices_out.to_numpy(), expected_indices)
