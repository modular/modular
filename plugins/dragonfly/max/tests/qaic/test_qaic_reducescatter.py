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
"""End-to-end test: `ops.reducescatter.sum` on dragonfly devices.

The dragonfly kernel for `mo.distributed.reducescatter.sum` adds no device code
of its own: it allreduces into a scratch buffer and copies each rank's rows
out. Both steps have their own tests, so this one guards how they combine,
which only shows when the op runs: a copy that reads the scratch buffer before
the collective has written it, a scratch buffer released while the device
still uses it, or rows cut at the wrong offsets.

A collective picks its transport once per process, so each transport has its
own targets: the `_qccl` ones set `QAIC_ENABLE_QSHMEM=0`. The rank count is the
target's `QAIC_DEVICE_COUNT`.
"""

import os

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_SIG_BYTES = 1024
_EXECUTES = 3


def _inputs(
    shape: tuple[int, int], num_devices: int, execute: int
) -> list[npt.NDArray[np.float16]]:
    """Returns one addend per rank whose sum is exact in fp16.

    An element carries its row, so rows cut at the wrong offset fail the
    compare, and its rank and the execute it belongs to, so a missing rank or
    a sum left over from an earlier execute does too.
    """
    rows, cols = shape
    base = np.arange(rows)[:, None] + (np.arange(cols) % 3)[None, :]
    return [
        (base + 128 * rank + execute).astype(np.float16)
        for rank in range(num_devices)
    ]


def _expected(
    inputs: list[npt.NDArray[np.float16]],
) -> list[npt.NDArray[np.float16]]:
    total = sum(x.astype(np.float32) for x in inputs)
    assert np.array_equal(total, total.astype(np.float16)), (
        "the reference sum must be exact in fp16"
    )
    # `array_split` gives the first `rows % ranks` shares one more row, which
    # is the op's split.
    return np.array_split(total.astype(np.float16), len(inputs), axis=0)


@pytest.mark.parametrize(
    "shape",
    [
        # No rows: every rank gets an empty output.
        (0, 64),
        # Fewer rows than ranks: the last ranks get empty outputs.
        (1, 64),
        (3, 64),
        # Fewer than two rows per rank at four ranks.
        (5, 64),
        # Splits evenly over two ranks and unevenly over four.
        (10, 64),
        # Past the 1-stage qshmem allreduce's capacity, and uneven at two and
        # four ranks.
        (129, 2048),
    ],
)
@pytest.mark.parametrize(
    "static_rows", [True, False], ids=["static", "symbolic"]
)
def test_qaic_reducescatter_sum(
    shape: tuple[int, int], static_rows: bool
) -> None:
    """Checks each device's rows of a reduce-scatter sum against a host sum.

    Each case sums one ``[rows, hidden]`` tensor per device and compares every
    device's rows bit for bit, over several executes of one compiled graph.
    The row count is either part of the graph or known only at execute time.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} dragonfly devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    rows, hidden = shape
    graph_shape = [rows if static_rows else "rows", hidden]
    with Graph(
        "qaic_reducescatter",
        input_types=[
            *(TensorType(DType.float16, graph_shape, d) for d in dev_refs),
            *(BufferType(DType.uint8, (_SIG_BYTES,), d) for d in dev_refs),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs[:num_devices]]
        signal_buffers = [value.buffer for value in graph.inputs[num_devices:]]
        graph.output(*ops.reducescatter.sum(tensors, signal_buffers))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    sig_bufs = [
        Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(d) for d in devs
    ]
    for execute in range(_EXECUTES):
        inputs_np = _inputs(shape, num_devices, execute)
        in_bufs = [
            Buffer.from_numpy(x).to(d)
            for x, d in zip(inputs_np, devs, strict=True)
        ]
        for d in devs:
            d.synchronize()

        results = model.execute(*in_bufs, *sig_bufs)

        expected = _expected(inputs_np)
        assert len(results) == num_devices
        for result, want in zip(results, expected, strict=True):
            assert isinstance(result, Buffer)
            np.testing.assert_array_equal(result.to_numpy(), want)


@pytest.mark.parametrize(
    "static_rows", [True, False], ids=["static", "symbolic"]
)
@pytest.mark.parametrize("rows", [3, 0])
def test_qaic_reducescatter_allgather_round_trip(
    rows: int, static_rows: bool
) -> None:
    """Checks that an allgather of a reduce-scatter's outputs gives every
    device the whole sum.

    Three rows give some ranks none at four ranks, so the allgather receives
    inputs of different lengths, some of them empty. Zero rows give every
    rank an empty share.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} dragonfly devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    shape = (rows, 64)
    graph_shape = [shape[0] if static_rows else "rows", shape[1]]
    with Graph(
        "qaic_reducescatter_allgather",
        input_types=[
            *(TensorType(DType.float16, graph_shape, d) for d in dev_refs),
            *(BufferType(DType.uint8, (_SIG_BYTES,), d) for d in dev_refs),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs[:num_devices]]
        signal_buffers = [value.buffer for value in graph.inputs[num_devices:]]
        shares = ops.reducescatter.sum(tensors, signal_buffers)
        graph.output(*ops.allgather(shares, signal_buffers, axis=0))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    sig_bufs = [
        Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(d) for d in devs
    ]
    inputs_np = _inputs(shape, num_devices, 0)
    in_bufs = [
        Buffer.from_numpy(x).to(d) for x, d in zip(inputs_np, devs, strict=True)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    total = np.concatenate(_expected(inputs_np), axis=0)
    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), total)


def test_qaic_reducescatter_allgather_row_counts_change() -> None:
    """Checks that one compiled round trip stays correct when the row count
    changes between executes, to and from zero.

    An empty execute returns before any copy or collective, so it must not
    leave state that breaks the next non-empty one. Nine rows give the ranks
    unequal shares at two and four ranks, three rows leave some empty at four.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} dragonfly devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    cols = 64
    with Graph(
        "qaic_reducescatter_allgather_rows",
        input_types=[
            *(TensorType(DType.float16, ["rows", cols], d) for d in dev_refs),
            *(BufferType(DType.uint8, (_SIG_BYTES,), d) for d in dev_refs),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs[:num_devices]]
        signal_buffers = [value.buffer for value in graph.inputs[num_devices:]]
        shares = ops.reducescatter.sum(tensors, signal_buffers)
        graph.output(*ops.allgather(shares, signal_buffers, axis=0))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    sig_bufs = [
        Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(d) for d in devs
    ]
    for execute, rows in enumerate([0, 3, 0, 9, 0, 3]):
        inputs_np = _inputs((rows, cols), num_devices, execute)
        in_bufs = [
            Buffer.from_numpy(x).to(d)
            for x, d in zip(inputs_np, devs, strict=True)
        ]
        for d in devs:
            d.synchronize()

        results = model.execute(*in_bufs, *sig_bufs)

        total = np.concatenate(_expected(inputs_np), axis=0)
        assert len(results) == num_devices
        for result in results:
            assert isinstance(result, Buffer)
            np.testing.assert_array_equal(
                result.to_numpy(), total, err_msg=f"{rows} rows"
            )
