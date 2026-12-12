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
"""Test the max.engine Python bindings with Max Graph when using explicit device."""

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops


def create_multi_device_graph_with_cpu_io() -> Graph:
    input_type = TensorType(
        dtype=DType.float32,
        shape=["batch", "channels"],
        device=DeviceRef.CPU(),
    )
    with Graph(
        "add", input_types=(input_type, input_type, input_type)
    ) as graph:
        assert isinstance(graph.inputs[0], TensorValue)
        assert isinstance(graph.inputs[1], TensorValue)
        assert isinstance(graph.inputs[2], TensorValue)
        gpu0_input0 = graph.inputs[0].to(DeviceRef.GPU(0))
        gpu1_input1 = graph.inputs[1].to(DeviceRef.GPU(1))
        gpu0_input2 = graph.inputs[2].to(DeviceRef.GPU(0))
        gpu0_input1 = gpu1_input1.to(DeviceRef.GPU(0))
        sum = ops.add(gpu0_input0, gpu0_input2)
        sum2 = ops.add(sum, gpu0_input1)
        cpu_output = sum2.to(DeviceRef.CPU())
        graph.output(cpu_output)
    return graph


def create_multi_device_graph_with_gpu_io() -> Graph:
    input_type0 = TensorType(
        dtype=DType.float32,
        shape=["batch", "channels"],
        device=DeviceRef.GPU(id=0),
    )
    input_type1 = TensorType(
        dtype=DType.float32,
        shape=["batch", "channels"],
        device=DeviceRef.GPU(id=1),
    )
    with Graph(
        "add", input_types=(input_type0, input_type1, input_type0)
    ) as graph:
        assert isinstance(graph.inputs[1], TensorValue)
        gpu0_input1 = graph.inputs[1].to(DeviceRef.GPU(0))
        sum = ops.add(graph.inputs[0], graph.inputs[2])
        sum2 = ops.add(sum, gpu0_input1)
        graph.output(sum2)
    return graph


def test_cpu_io_graph_execution() -> None:
    """Tests multi-device transfers where inputs/outputs are on cpu."""
    graph = create_multi_device_graph_with_cpu_io()
    # Check built graph
    assert str(DeviceRef.GPU(0)) in str(graph)
    assert str(DeviceRef.GPU(1)) in str(graph)
    host = CPU()
    device0 = Accelerator(0)
    device1 = Accelerator(1)
    session = InferenceSession(devices=[host, device0, device1])
    compiled = session.load(graph)
    # Check Compiled Graph
    assert str(host) == str(compiled.devices[0])
    assert str(device0) == str(compiled.devices[1])
    assert str(device1) == str(compiled.devices[2])
    a_np = np.ones((1, 1)).astype(np.float32)
    b_np = np.ones((1, 1)).astype(np.float32)
    c_np = np.ones((1, 1)).astype(np.float32)
    a = Buffer.from_numpy(a_np)
    b = Buffer.from_numpy(b_np)
    c = Buffer.from_numpy(b_np)
    output = compiled.execute(a, b, c)
    assert isinstance(output[0], Buffer)
    # Check Executed Graph
    assert np.allclose((a_np + b_np + c_np), output[0].to_numpy())


def test_gpu_io_graph_execution() -> None:
    """Tests multi-device transfers where inputs/outputs are on cpu."""
    graph = create_multi_device_graph_with_gpu_io()
    # Check built graph
    assert str(DeviceRef.GPU(0)) in str(graph)
    assert str(DeviceRef.GPU(1)) in str(graph)
    host = CPU()
    device0 = Accelerator(0)
    device1 = Accelerator(1)
    session = InferenceSession(devices=[host, device0, device1])
    compiled = session.load(graph)
    # Check Compiled Graph
    assert str(host) == str(compiled.devices[0])
    assert str(device0) == str(compiled.devices[1])
    assert str(device1) == str(compiled.devices[2])
    a_np = np.ones((1, 1)).astype(np.float32)
    b_np = np.ones((1, 1)).astype(np.float32)
    c_np = np.ones((1, 1)).astype(np.float32)
    a = Buffer.from_numpy(a_np).to(device0)
    b = Buffer.from_numpy(b_np).to(device1)
    c = Buffer.from_numpy(b_np).to(device0)
    output = compiled.execute(a, b, c)
    assert isinstance(output[0], Buffer)
    # Check Executed Graph
    assert np.allclose((a_np + b_np + c_np), output[0].to(host).to_numpy())


def _two_gpu_session() -> InferenceSession:
    return InferenceSession(devices=[CPU(), Accelerator(0), Accelerator(1)])


def test_kernel_result_to_other_gpu() -> None:
    """Moves a GPU kernel's result to the other GPU.

    The copy to GPU 1 must wait for the add on GPU 0. The graph runs at a
    small size and at 1024 elements.
    """
    with Graph(
        "kernel_result_to_other_gpu",
        input_types=[TensorType(DType.float32, ["n"], device=DeviceRef.CPU())],
    ) as graph:
        x = graph.inputs[0].tensor.to(DeviceRef.GPU(0))
        doubled = (x + x).to(DeviceRef.GPU(1))
        graph.output(doubled.to(DeviceRef.CPU()))
    compiled = _two_gpu_session().load(graph)

    for n in (4, 1024):
        x_np = np.arange(n, dtype=np.float32)
        output = compiled.execute(Buffer.from_numpy(x_np))[0]
        assert isinstance(output, Buffer)
        np.testing.assert_array_equal(output.to_numpy(), 2 * x_np)


def test_distributed_matmul() -> None:
    """Gathers per-GPU matmul results on GPU 0.

    The weights `2 * eye(4)` live on GPU 0 and are split across the GPUs.
    Column-parallel splits the weight columns and concatenates the two
    products. Row-parallel splits the weight rows and the input columns and
    adds the two partial products. Each moves GPU 1's product to GPU 0.
    """
    gpu0, gpu1 = DeviceRef.GPU(0), DeviceRef.GPU(1)
    with Graph(
        "distributed_matmul",
        input_types=[TensorType(DType.float32, [4, 4], device=DeviceRef.CPU())],
    ) as graph:
        a = graph.inputs[0].tensor
        weights = ops.constant(
            2 * np.eye(4, dtype=np.float32), DType.float32, device=gpu0
        )

        w_left, w_right = ops.split(weights, [2, 2], axis=1)
        left = a.to(gpu0) @ w_left.to(gpu0)
        right = (a.to(gpu1) @ w_right.to(gpu1)).to(gpu0)
        column_parallel = ops.concat([left, right], axis=1)

        w_top, w_bottom = ops.split(weights, [2, 2], axis=0)
        a_left, a_right = ops.split(a, [2, 2], axis=1)
        partial0 = a_left.to(gpu0) @ w_top.to(gpu0)
        partial1 = (a_right.to(gpu1) @ w_bottom.to(gpu1)).to(gpu0)
        row_parallel = partial0 + partial1

        graph.output(
            column_parallel.to(DeviceRef.CPU()),
            row_parallel.to(DeviceRef.CPU()),
        )
    compiled = _two_gpu_session().load(graph)

    a_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    column_out, row_out = compiled.execute(Buffer.from_numpy(a_np))
    assert isinstance(column_out, Buffer)
    assert isinstance(row_out, Buffer)
    np.testing.assert_allclose(column_out.to_numpy(), 2 * a_np)
    np.testing.assert_allclose(row_out.to_numpy(), 2 * a_np)
