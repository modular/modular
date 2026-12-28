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
        # Fewer than two rows per rank at four ranks.
        (5, 64),
        # Splits evenly over two ranks and unevenly over four.
        (10, 64),
        # Past the 1-stage qshmem allreduce's capacity, and uneven at two and
        # four ranks.
        (129, 2048),
    ],
)
def test_qaic_reducescatter_sum(shape: tuple[int, int]) -> None:
    """Checks each device's rows of a reduce-scatter sum against a host sum.

    Each case sums one ``[rows, hidden]`` tensor per device and compares every
    device's rows bit for bit, over several executes of one compiled graph.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} dragonfly devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    with Graph(
        "qaic_reducescatter",
        input_types=[
            *(TensorType(DType.float16, shape, d) for d in dev_refs),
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
