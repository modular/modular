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
"""Tests for ops.tile."""

import numpy as np
import pytest
from max._core.dialects import kgen, mo
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DevicePlacementPolicy, DeviceRef, Graph, TensorType, ops


def test_tile_1d(session: InferenceSession) -> None:
    """tile on a 1D CPU tensor repeats elements correctly."""
    with Graph(
        "tile_1d",
        input_types=[TensorType(DType.float32, [3], device=DeviceRef.CPU())],
    ) as graph:
        out = ops.tile(graph.inputs[0].tensor, repeats=[2])
        graph.output(out)

    model = session.load(graph)
    input_data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    output = model.execute(Buffer.from_dlpack(input_data))[0]
    assert isinstance(output, Buffer)
    np.testing.assert_array_equal(
        output.to_numpy(), np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    )


def test_tile_2d(session: InferenceSession) -> None:
    """tile on a 2D CPU tensor tiles along both dimensions correctly."""
    with Graph(
        "tile_2d",
        input_types=[TensorType(DType.float32, [2, 2], device=DeviceRef.CPU())],
    ) as graph:
        out = ops.tile(graph.inputs[0].tensor, repeats=[2, 3])
        graph.output(out)

    model = session.load(graph)
    input_data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    output = model.execute(Buffer.from_dlpack(input_data))[0]
    assert isinstance(output, Buffer)
    expected = np.tile(input_data, (2, 3))
    np.testing.assert_array_equal(output.to_numpy(), expected)


@pytest.mark.skipif(
    accelerator_count() == 0, reason="requires a GPU to tile on device"
)
def test_tile_on_gpu_stays_on_device(session: InferenceSession) -> None:
    """ops.tile runs on the GPU without staging the input through the CPU."""
    with Graph(
        "tile_gpu",
        input_types=[TensorType(DType.float32, [3], device=DeviceRef.GPU())],
        strict_device_placement=DevicePlacementPolicy.Error,
    ) as graph:
        out = ops.tile(graph.inputs[0].tensor, repeats=[2])
        assert out.device == DeviceRef.GPU()
        graph.output(out)

    # The graph must not have picked up an implicit host round-trip.
    assert "mo.transfer" not in str(graph)

    model = session.load(graph)
    gpu = Accelerator()
    input_data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    output = model.execute(Buffer.from_dlpack(input_data).to(gpu))[0]
    assert isinstance(output, Buffer)
    assert output.device == gpu
    np.testing.assert_array_equal(
        output.to_numpy(), np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    )


@pytest.mark.skipif(
    accelerator_count() == 0, reason="requires a GPU to tile on device"
)
def test_tile_on_gpu_runtime_repeats(session: InferenceSession) -> None:
    """mo.tile on the GPU re-reads repeats computed on the GPU every run.

    `ops.tile` takes only `DimLike` repeats, so the graph builds `mo.tile`
    directly to feed it a run-time tensor. The repeats are `-neg`, computed on
    the GPU and moved to the host, where `mo.tile` reads them.
    """
    gpu = DeviceRef.GPU()
    with Graph(
        "tile_gpu_runtime_repeats",
        input_types=[TensorType(DType.int64, [2], device=gpu)],
    ) as graph:
        (neg,) = (value.tensor for value in graph.inputs)
        x = ops.constant(
            np.arange(6, dtype=np.int32).reshape(2, 3), DType.int32, device=gpu
        )
        repeats = ops.negate(neg).to(DeviceRef.CPU())
        tiled = Graph.current._add_op_generated(
            mo.TileOp,
            TensorType(DType.int32, ["rows", "cols"], device=gpu),
            x,
            repeats,
            kgen.ParamDeclArrayAttr([]),
        )[0].tensor
        graph.output(tiled.to(DeviceRef.CPU()))
    model = session.load(graph)

    x_np = np.arange(6, dtype=np.int32).reshape(2, 3)
    for neg_np in ([-1, -1], [-3, -2]):
        output = model.execute(
            Buffer.from_numpy(np.array(neg_np, dtype=np.int64)).to(
                model.input_devices[0]
            )
        )[0]
        assert isinstance(output, Buffer)
        np.testing.assert_array_equal(
            output.to_numpy(), np.tile(x_np, [-r for r in neg_np])
        )
