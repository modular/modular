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
"""Dragonfly graph coverage for the shape ops.

`rebind` asserts a shape on the host and `shape_to_tensor` turns a shape into a
host tensor. Neither moves device data; these tests check that the values they
produce still feed device kernels correctly.
"""

import numpy as np
import pytest
from _graph_test_utils import execute, load_model, to_device
from max.driver import Accelerator
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, ops


@pytest.mark.parametrize("shape", [(8, 16), (1, 1), (33, 65)])
def test_rebind_symbolic_then_add(shape: tuple[int, int]) -> None:
    """Rebinds n, m to n, m, keeping the dims symbolic, then adds a constant."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", "m"], device=dev_ref)]
    with Graph("qaic_rebind_symbolic", input_types=types) as graph:
        x = ops.rebind(graph.inputs[0].tensor, ["n", "m"])
        graph.output(x + 1.0)
    model = load_model(graph, dev)

    rng = np.random.default_rng(0)
    data = rng.standard_normal(shape, dtype=np.float32)
    (actual,) = execute(model, *to_device(dev, data))
    assert actual.shape == shape
    np.testing.assert_allclose(actual, data + 1.0, rtol=1e-5, atol=1e-5)


def test_rebind_symbolic_to_static() -> None:
    """Rebinds n, 16 to the static 8, 16 that the run then uses."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", 16], device=dev_ref)]
    with Graph("qaic_rebind_static", input_types=types) as graph:
        x = ops.rebind(graph.inputs[0].tensor, [8, 16])
        assert x.shape == [8, 16]
        graph.output(x + 1.0)
    model = load_model(graph, dev)

    rng = np.random.default_rng(1)
    data = rng.standard_normal((8, 16), dtype=np.float32)
    (actual,) = execute(model, *to_device(dev, data))
    assert actual.shape == (8, 16)
    np.testing.assert_allclose(actual, data + 1.0, rtol=1e-5, atol=1e-5)


def test_rebind_runtime_mismatch() -> None:
    """Fails the launch when the run's shape breaks the asserted one."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", 16], device=dev_ref)]
    with Graph("qaic_rebind_mismatch", input_types=types) as graph:
        graph.output(ops.rebind(graph.inputs[0].tensor, [8, 16]) + 1.0)
    model = load_model(graph, dev)

    data = np.zeros((9, 16), dtype=np.float32)
    with pytest.raises(Exception, match="rebind shape check failed"):
        execute(model, *to_device(dev, data))


@pytest.mark.parametrize(
    "shape", [(8, 16), (5,), (2, 3, 4)], ids=["rank2", "rank1", "rank3"]
)
def test_shape_to_tensor_static(shape: tuple[int, ...]) -> None:
    """Reads back a static shape, whatever the rank."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, shape, device=dev_ref)]
    with Graph(
        f"qaic_shape_to_tensor_static_{len(shape)}", input_types=types
    ) as graph:
        shape_tensor = ops.shape_to_tensor(graph.inputs[0].tensor.shape)
        assert shape_tensor.dtype == DType.int64
        assert shape_tensor.shape == [len(shape)]
        assert shape_tensor.device == DeviceRef.CPU()
        graph.output(shape_tensor)
    model = load_model(graph, dev, host_values=True)

    data = np.zeros(shape, dtype=np.float32)
    (actual,) = execute(model, *to_device(dev, data))
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, np.array(shape, dtype=np.int64))


def test_shape_to_tensor_symbolic() -> None:
    """Reads back the run's own dims when both are symbolic, at three shapes."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", "m"], device=dev_ref)]
    with Graph("qaic_shape_to_tensor_symbolic", input_types=types) as graph:
        graph.output(ops.shape_to_tensor(graph.inputs[0].tensor.shape))
    model = load_model(graph, dev, host_values=True)

    for shape in [(8, 16), (1, 1), (33, 65)]:
        data = np.zeros(shape, dtype=np.float32)
        (actual,) = execute(model, *to_device(dev, data))
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, np.array(shape, dtype=np.int64))


def test_shape_to_tensor_mixed_static_symbolic() -> None:
    """Reads back a shape with one symbolic and one static dim."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", 16], device=dev_ref)]
    with Graph("qaic_shape_to_tensor_mixed", input_types=types) as graph:
        graph.output(ops.shape_to_tensor(graph.inputs[0].tensor.shape))
    model = load_model(graph, dev, host_values=True)

    for n in [1, 7, 64]:
        data = np.zeros((n, 16), dtype=np.float32)
        (actual,) = execute(model, *to_device(dev, data))
        np.testing.assert_array_equal(actual, np.array([n, 16], dtype=np.int64))


def test_shape_to_tensor_host_arithmetic() -> None:
    """Does host arithmetic on the shape tensor, as the models do to derive a
    step's row count, and stacks it with a host constant."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [TensorType(DType.float32, ["n", "m"], device=dev_ref)]
    with Graph("qaic_shape_to_tensor_arithmetic", input_types=types) as graph:
        shape_tensor = ops.shape_to_tensor(graph.inputs[0].tensor.shape)
        zeros = ops.constant(
            np.zeros((2,), dtype=np.int64), DType.int64, device=DeviceRef.CPU()
        )
        graph.output(shape_tensor - 1, ops.stack([zeros, shape_tensor]))
    model = load_model(graph, dev, host_values=True)

    for shape in [(8, 16), (1, 1), (33, 65)]:
        data = np.zeros(shape, dtype=np.float32)
        minus_one, stacked = execute(model, *to_device(dev, data))
        expected = np.array(shape, dtype=np.int64)
        np.testing.assert_array_equal(minus_one, expected - 1)
        np.testing.assert_array_equal(
            stacked, np.stack([np.zeros(2, dtype=np.int64), expected])
        )


def test_shape_to_tensor_predicate_picks_device_branch() -> None:
    """Branches on the host shape tensor, as the dragonfly decode and prefill
    layers do, and runs the chosen device branch."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    threshold = 4
    x_type = TensorType(DType.float32, ["n"], device=dev_ref)
    with Graph("qaic_shape_to_tensor_cond", input_types=[x_type]) as graph:
        x = graph.inputs[0].tensor
        n = ops.shape_to_tensor(x.shape)[0]
        (branch,) = ops.cond(
            n > threshold, [x_type], lambda: x + 1.0, lambda: x - 1.0
        )
        graph.output(branch)
    model = load_model(graph, dev, host_values=True)

    for rows in [3, 4, 5, 64]:
        data = np.arange(rows, dtype=np.float32)
        (actual,) = execute(model, *to_device(dev, data))
        expected = data + 1.0 if rows > threshold else data - 1.0
        np.testing.assert_array_equal(actual, expected)
