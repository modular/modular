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
"""Dragonfly graph coverage for the buffer ops.

A buffer is mutable device state. `buffer_create` allocates one inside a graph,
`buffer_store` and `buffer_store_slice` write a tensor into one in place, and
`buffer_load` reads one back as a tensor.
"""

import numpy as np
import pytest
from _graph_test_utils import execute, load_model, to_device
from max.driver import Accelerator
from max.dtype import DType
from max.engine import Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from numpy.typing import NDArray


def _load_init_model(
    dev: Accelerator, shape: tuple[int, ...], init_value: float
) -> Model:
    """Loads a graph that returns a freshly created buffer, read back."""
    dev_ref = DeviceRef.from_device(dev)
    with Graph("qaic_buffer_create_init") as graph:
        buffer = ops.buffer_create(
            BufferType(DType.float32, shape, device=dev_ref),
            init_value=init_value,
        )
        graph.output(ops.buffer_load(buffer))
    return load_model(graph, dev)


@pytest.mark.parametrize(
    ("shape", "init_value"), [((4,), 3.0), ((8, 16), -1.5)]
)
def test_buffer_create_init_value(
    shape: tuple[int, ...], init_value: float
) -> None:
    """Fills the buffer with `init_value` when the model loads."""
    dev = Accelerator(0)
    model = _load_init_model(dev, shape, init_value)
    (actual,) = execute(model)
    assert actual.shape == shape
    np.testing.assert_array_equal(
        actual, np.full(shape, init_value, dtype=np.float32)
    )


def test_buffer_create_init_value_persists() -> None:
    """Keeps a buffer's mutations across executions rather than re-filling it.

    The graph adds its input (all ones) to a buffer created with
    `init_value=2.5` and stores the sum back. Were the buffer re-created on
    every call, each call would return 3.5; because it is filled once when the
    model loads, the k-th call returns 2.5 + k.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    shape = (4,)
    types = [TensorType(DType.float32, shape, device=dev_ref)]
    with Graph("qaic_buffer_create_persist", input_types=types) as graph:
        buffer = ops.buffer_create(
            BufferType(DType.float32, shape, device=dev_ref), init_value=2.5
        )
        updated = ops.buffer_load(buffer) + graph.inputs[0].tensor
        ops.buffer_store(buffer, updated)
        graph.output(updated)
    model = load_model(graph, dev)

    ones = to_device(dev, np.ones(shape, dtype=np.float32))
    for call in range(1, 4):
        (actual,) = execute(model, *ones)
        np.testing.assert_allclose(
            actual,
            np.full(shape, 2.5 + call, dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize(
    ("dtype", "shape"), [(np.float16, (4,)), (np.float32, (8, 16))]
)
def test_buffer_create_scratch_store_load(
    dtype: type[np.floating], shape: tuple[int, ...]
) -> None:
    """Stores an input into a buffer made without an init value and loads it
    back."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    graph_dtype = DType.from_numpy(np.dtype(dtype))
    types = [TensorType(graph_dtype, shape, device=dev_ref)]
    with Graph("qaic_buffer_create_scratch", input_types=types) as graph:
        scratch = ops.buffer_create(
            BufferType(graph_dtype, shape, device=dev_ref)
        )
        ops.buffer_store(scratch, graph.inputs[0].tensor)
        graph.output(ops.buffer_load(scratch))
    model = load_model(graph, dev)

    rng = np.random.default_rng(0)
    # Each call stores a new input into the per-call scratch buffer, so it
    # must read back that input and not the previous call's.
    for _ in range(2):
        data: NDArray[np.generic] = rng.standard_normal(
            shape, dtype=np.float32
        ).astype(dtype)
        (actual,) = execute(model, *to_device(dev, data))
        np.testing.assert_array_equal(actual, data)


@pytest.mark.parametrize(
    ("dtype", "shape"), [(np.float32, (8, 16)), (np.float16, (4, 32))]
)
def test_buffer_store_input_buffer(
    dtype: type[np.floating], shape: tuple[int, ...]
) -> None:
    """Overwrites a buffer input with a tensor input, in place."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    graph_dtype = DType.from_numpy(np.dtype(dtype))
    types = [
        BufferType(graph_dtype, shape, device=dev_ref),
        TensorType(graph_dtype, shape, device=dev_ref),
    ]
    with Graph("qaic_buffer_store", input_types=types) as graph:
        buffer = graph.inputs[0].buffer
        ops.buffer_store(buffer, graph.inputs[1].tensor)
        graph.output(ops.buffer_load(buffer))
    model = load_model(graph, dev)

    rng = np.random.default_rng(0)
    for _ in range(2):
        initial: NDArray[np.generic] = rng.standard_normal(
            shape, dtype=np.float32
        ).astype(dtype)
        source: NDArray[np.generic] = rng.standard_normal(
            shape, dtype=np.float32
        ).astype(dtype)
        buffer_in, source_in = to_device(dev, initial, source)
        (loaded,) = execute(model, buffer_in, source_in)
        np.testing.assert_array_equal(buffer_in.to_numpy(), source)
        np.testing.assert_array_equal(loaded, source)


@pytest.mark.parametrize(
    ("dtype", "shape", "indices", "source_shape"),
    [
        (np.float32, (8, 16), (slice(2, 4),), (2, 16)),
        (np.float16, (8, 16), (5, slice(4, 12)), (8,)),
    ],
    ids=["row_slice", "int_and_column_slice"],
)
def test_buffer_store_slice(
    dtype: type[np.floating],
    shape: tuple[int, ...],
    indices: tuple[int | slice, ...],
    source_shape: tuple[int, ...],
) -> None:
    """Overwrites one slice of a buffer input and leaves the rest unchanged."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    graph_dtype = DType.from_numpy(np.dtype(dtype))
    types = [
        BufferType(graph_dtype, shape, device=dev_ref),
        TensorType(graph_dtype, source_shape, device=dev_ref),
    ]
    with Graph("qaic_buffer_store_slice", input_types=types) as graph:
        buffer = graph.inputs[0].buffer
        ops.buffer_store_slice(buffer, graph.inputs[1].tensor, list(indices))
        graph.output(ops.buffer_load(buffer))
    model = load_model(graph, dev)

    rng = np.random.default_rng(0)
    for _ in range(2):
        initial: NDArray[np.generic] = rng.standard_normal(
            shape, dtype=np.float32
        ).astype(dtype)
        source: NDArray[np.generic] = rng.standard_normal(
            source_shape, dtype=np.float32
        ).astype(dtype)
        expected = initial.copy()
        expected[indices] = source
        buffer_in, source_in = to_device(dev, initial, source)
        (loaded,) = execute(model, buffer_in, source_in)
        np.testing.assert_array_equal(buffer_in.to_numpy(), expected)
        np.testing.assert_array_equal(loaded, expected)
