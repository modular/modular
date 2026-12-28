# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""End-to-end tests: graph API ops on QAIC hardware."""

from pathlib import Path

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import scatter_nd_skip_oob_indices


def test_qaic_device_and_constant() -> None:
    """Verify QAIC device is accessible and a constant graph loads/executes."""
    dev = Accelerator(0)

    with Graph("hello_qaic", input_types=()) as graph:
        out = ops.constant(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)
    (result,) = model.execute()
    np.testing.assert_array_equal(result.to_numpy(), [1.0, 2.0, 3.0])


def test_qaic_custom_op_scale() -> None:
    """Custom op scale-by-two via graph API on QAIC device."""
    mojo_kernels = Path(__file__).parent / "ops.mojoc"
    dev = Accelerator(0)
    input_type = TensorType(
        dtype=DType.float32, shape=(8,), device=DeviceRef.from_device(dev)
    )
    with Graph(
        "qaic_scale",
        input_types=[input_type],
        custom_extensions=[mojo_kernels],
    ) as graph:
        out = ops.custom(
            name="qaic_scale_by_two",
            device=DeviceRef.from_device(dev),
            values=[graph.inputs[0]],
            out_types=[input_type],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    a_buf = Buffer.from_numpy(a).to(dev)

    (result,) = model.execute(a_buf)
    np.testing.assert_allclose(result.to_numpy(), a * 2, rtol=1e-5)


# def test_qaic_split() -> None:
#     """Graph API split: split a tensor along axis=0 into equal chunks on QAIC device."""
#     dev = Accelerator(0)
#     input_type = TensorType(
#         dtype=DType.float32, shape=(4, 4), device=DeviceRef.from_device(dev)
#     )
#     with Graph("qaic_split", input_types=[input_type]) as graph:
#         a, b = ops.split(graph.inputs[0], split_sizes=[2, 2], axis=0)
#         graph.output(a, b)

#     session = InferenceSession(devices=[dev])
#     model = session.load(graph)

#     data = np.arange(16, dtype=np.float32).reshape(4, 4)
#     expected_a, expected_b = np.split(data, 2, axis=0)

#     data_buf = Buffer.from_numpy(data).to(dev)
#     result_a, result_b = model.execute(data_buf)
#     np.testing.assert_allclose(result_a.to_numpy(), expected_a, rtol=1e-5)
#     np.testing.assert_allclose(result_b.to_numpy(), expected_b, rtol=1e-5)


def test_qaic_gather() -> None:
    """Graph API gather: select rows from a 2D tensor on QAIC device."""
    dev = Accelerator(0)
    input_type = TensorType(
        dtype=DType.float32, shape=(4, 3), device=DeviceRef.from_device(dev)
    )
    indices_type = TensorType(
        dtype=DType.int64, shape=(2,), device=DeviceRef.from_device(dev)
    )
    with Graph("qaic_gather", input_types=[input_type, indices_type]) as graph:
        out = ops.gather(graph.inputs[0], graph.inputs[1], axis=0)
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    data = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([2, 0], dtype=np.int64)
    expected = data[indices]

    data_buf = Buffer.from_numpy(data).to(dev)
    indices_buf = Buffer.from_numpy(indices).to(dev)

    (result,) = model.execute(data_buf, indices_buf)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-5)


def test_qaic_gather_multirow() -> None:
    """Gather with many output rows and a last-axis width below the SIMD width.

    Regression for the multi-row gather bug: the NPU elementwise wrapper
    processed ``simd_width`` contiguous output elements per bulk invocation
    using a single delinearized coordinate. When the gathered last-axis
    width (here 16) is smaller than the SIMD width, a bulk chunk straddles
    row boundaries and reads physically-adjacent table rows instead of the
    next gathered rows. 512 rows also forces the work across all cores.
    """
    dev = Accelerator(0)
    rows, cols, n_idx = 1024, 16, 512
    input_type = TensorType(
        dtype=DType.float16,
        shape=(rows, cols),
        device=DeviceRef.from_device(dev),
    )
    indices_type = TensorType(
        dtype=DType.int32, shape=(n_idx,), device=DeviceRef.from_device(dev)
    )
    with Graph(
        "qaic_gather_multirow", input_types=[input_type, indices_type]
    ) as graph:
        out = ops.gather(graph.inputs[0], graph.inputs[1], axis=0)
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    # Row i holds the constant value i (exactly representable in fp16 for
    # i < 2048), so a row-crossing read yields a detectably wrong value.
    data = np.tile(
        np.arange(rows, dtype=np.float16).reshape(rows, 1), (1, cols)
    )
    indices = (np.arange(n_idx, dtype=np.int32) * 7) % rows
    expected = data[indices]

    data_buf = Buffer.from_numpy(data).to(dev)
    indices_buf = Buffer.from_numpy(indices).to(dev)

    (result,) = model.execute(data_buf, indices_buf)
    np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_scatter_nd_skip_oob_indices() -> None:
    """Graph API gather_scatter.scatter_nd.skip_oob_indices: scatter updates, skip OOB indices on QAIC device."""
    dev = Accelerator(0)
    device_ref = DeviceRef.from_device(dev)
    input_type = TensorType(dtype=DType.float32, shape=(5,), device=device_ref)
    with Graph(
        "qaic_scatter_nd_skip_oob_indices", input_types=[input_type]
    ) as graph:
        input_val = graph.inputs[0].tensor
        # The middle index (-999) is out of bounds and must be skipped.
        updates = ops.constant(
            [10.0, 15.0, 20.0], DType.float32, device=device_ref
        )
        indices = ops.constant(
            [[1], [-999], [3]], DType.int32, device=device_ref
        )
        out = scatter_nd_skip_oob_indices(input_val, updates, indices)
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    # Index 1 -> 10.0, index 3 -> 20.0; the OOB update (15.0) is dropped.
    expected = np.array([1.0, 10.0, 3.0, 20.0, 5.0], dtype=np.float32)

    data_buf = Buffer.from_numpy(data).to(dev)
    (result,) = model.execute(data_buf)
    np.testing.assert_equal(result.to_numpy(), expected)


# def test_qaic_broadcast_to() -> None:
#     """Graph API broadcast_to: expand a tensor to a larger shape on QAIC device."""
#     dev = Accelerator(0)
#     input_type = TensorType(
#         dtype=DType.float32, shape=(1, 4), device=DeviceRef.from_device(dev)
#     )
#     with Graph("qaic_broadcast_to", input_types=[input_type]) as graph:
#         out = ops.broadcast_to(graph.inputs[0], shape=[3, 4])
#         graph.output(out)

#     session = InferenceSession(devices=[dev])
#     model = session.load(graph)

#     data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
#     expected = np.broadcast_to(data, (3, 4)).copy()

#     data_buf = Buffer.from_numpy(data).to(dev)
#     (result,) = model.execute(data_buf)
#     np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-5)


# def test_qaic_band_part() -> None:
#     """Graph API band_part: extract lower triangular on QAIC device."""
#     dev = Accelerator(0)
#     input_type = TensorType(
#         dtype=DType.float32, shape=(4, 4), device=DeviceRef.from_device(dev)
#     )
#     with Graph("qaic_band_part", input_types=[input_type]) as graph:
#         out = ops.band_part(graph.inputs[0], num_lower=-1, num_upper=0)
#         graph.output(out)

#     session = InferenceSession(devices=[dev])
#     model = session.load(graph)

#     data = np.arange(16, dtype=np.float32).reshape(4, 4)
#     expected = np.tril(data)

#     data_buf = Buffer.from_numpy(data).to(dev)
#     (result,) = model.execute(data_buf)
#     np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-5)


# def test_qaic_transpose() -> None:
#     """Graph API transpose: permute axes of a 3D tensor on QAIC device."""
#     dev = Accelerator(0)
#     input_type = TensorType(
#         dtype=DType.float32, shape=(2, 3, 4), device=DeviceRef.from_device(dev)
#     )
#     with Graph("qaic_transpose", input_types=[input_type]) as graph:
#         out = ops.transpose(graph.inputs[0], 0, 2)
#         graph.output(out)

#     session = InferenceSession(devices=[dev])
#     model = session.load(graph)

#     data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
#     expected = np.transpose(data, (2, 1, 0))

#     data_buf = Buffer.from_numpy(data).to(dev)
#     (result,) = model.execute(data_buf)
#     np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-5)


def test_graph_api_add_npu() -> None:
    """Graph API add: build, compile, execute on NPU, verify results."""
    dev = Accelerator(0)
    input_type = TensorType(
        dtype=DType.float32, shape=(8,), device=DeviceRef.from_device(dev)
    )
    with Graph("npu_add", input_types=(input_type, input_type)) as graph:
        out = ops.add(graph.inputs[0], graph.inputs[1])
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    b = np.array(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], dtype=np.float32
    )
    expected = a + b

    a_buf = Buffer.from_numpy(a).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b).to(model.input_devices[1])

    (result,) = model.execute(a_buf, b_buf)
    actual = result.to_numpy()

    assert actual.shape == (8,)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_graph_api_add_mul_npu() -> None:
    """Graph API add+mul chain: two fused elementwise ops on NPU."""
    dev = Accelerator(0)
    input_type = TensorType(
        dtype=DType.float32, shape=(8,), device=DeviceRef.from_device(dev)
    )
    with Graph(
        "npu_add_mul", input_types=(input_type, input_type, input_type)
    ) as graph:
        sum_ = ops.add(graph.inputs[0], graph.inputs[1])
        out = ops.mul(sum_, graph.inputs[2])
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    b = np.array(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], dtype=np.float32
    )
    c = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float32)
    expected = (a + b) * c

    a_buf = Buffer.from_numpy(a).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b).to(model.input_devices[1])
    c_buf = Buffer.from_numpy(c).to(model.input_devices[2])

    (result,) = model.execute(a_buf, b_buf, c_buf)
    actual = result.to_numpy()

    assert actual.shape == (8,)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
