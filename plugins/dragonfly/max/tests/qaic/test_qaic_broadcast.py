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
"""Graph ops.distributed_broadcast at the target's rank count.

`test_ops.py` covers the op at 2 ranks; this file reads `QAIC_DEVICE_COUNT`
so a separate target can run it at 16 ranks.
"""

import os

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops


def test_qaic_broadcast() -> None:
    """Graph ops.distributed_broadcast across n devices: dispatches to the qaic
    mo.distributed.broadcast overlay backed by qccl_broadcast.

    The input lives on device 0 (the root); every device's output must receive
    the root's data. Values stay in [0, 100) so the fp16 round-trip is exact and
    the broadcast can be checked for bit equality.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")

    shape = (64, 128)
    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    src_np = (
        (np.arange(int(np.prod(shape))) % 100).reshape(shape).astype(np.float16)
    )

    # qccl ignores the signal buffers (it has its own JIT semaphores); the count
    # of signal buffers determines the participating devices.
    sig_bytes = 1024
    input_type = TensorType(
        dtype=DType.float16, shape=shape, device=dev_refs[0]
    )
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_broadcast",
        input_types=[input_type, *signal_types],
    ) as graph:
        tensor_input = graph.inputs[0].tensor
        signal_buffers = [
            graph.inputs[1 + i].buffer for i in range(num_devices)
        ]
        outputs = ops.distributed_broadcast(tensor_input, signal_buffers)
        graph.output(*outputs)

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_buf = Buffer.from_numpy(src_np).to(devs[0])
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(in_buf, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), src_np)
