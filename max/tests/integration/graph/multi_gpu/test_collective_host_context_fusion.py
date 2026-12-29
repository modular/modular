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

"""Tests collectives whose fused views read a slice of another tensor.

A fused slice can add a host device context to the contexts the graph compiler
passes to the collective kernel (GEX-4629). The kernel must still launch on
its GPU contexts only.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer, Device, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn.legacy import Signals

NUM_GPUS = 2
ROWS = 16
DIM = 64


def _session() -> tuple[InferenceSession, list[Device]]:
    devices: list[Device] = [Accelerator(i) for i in range(NUM_GPUS)]
    return InferenceSession(devices=[CPU(), *devices]), devices


def test_allreduce_epilogue_reads_slice() -> None:
    """Fuses ``residual + gate * allreduce(x)``, with ``gate`` a slice."""
    if accelerator_count() < NUM_GPUS:
        pytest.skip(f"Test requires {NUM_GPUS} GPUs")

    gpus = [DeviceRef.GPU(i) for i in range(NUM_GPUS)]
    signals = Signals(devices=gpus)
    tensor_types = [
        *(TensorType(DType.float32, [ROWS, DIM], device=d) for d in gpus),
        *(TensorType(DType.float32, [ROWS, DIM], device=d) for d in gpus),
        *(TensorType(DType.float32, [1, 3 * DIM], device=d) for d in gpus),
    ]
    input_types = tensor_types + list(signals.input_types())
    with Graph("allreduce_slice_epilogue", input_types=input_types) as graph:
        xs = [graph.inputs[i].tensor for i in range(NUM_GPUS)]
        residuals = [graph.inputs[NUM_GPUS + i].tensor for i in range(NUM_GPUS)]
        mods = [graph.inputs[2 * NUM_GPUS + i].tensor for i in range(NUM_GPUS)]
        signal_buffers = [inp.buffer for inp in graph.inputs[3 * NUM_GPUS :]]
        reduced = ops.allreduce.sum(xs, signal_buffers)
        graph.output(
            *(
                residual + mod[:, 2 * DIM :] * out
                for residual, mod, out in zip(
                    residuals, mods, reduced, strict=True
                )
            )
        )

    session, devices = _session()
    compiled = session.load(graph)

    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((NUM_GPUS, ROWS, DIM)).astype(np.float32)
    residual_np = rng.standard_normal((ROWS, DIM)).astype(np.float32)
    mod_np = rng.standard_normal((1, 3 * DIM)).astype(np.float32)
    outputs = compiled.execute(
        *(Buffer.from_numpy(x_np[i]).to(d) for i, d in enumerate(devices)),
        *(Buffer.from_numpy(residual_np).to(d) for d in devices),
        *(Buffer.from_numpy(mod_np).to(d) for d in devices),
        *signals.buffers(),
    )

    expected = residual_np + mod_np[:, 2 * DIM :] * x_np.sum(axis=0)
    for output in outputs:
        assert isinstance(output, Buffer)
        np.testing.assert_allclose(
            output.to(CPU()).to_numpy(), expected, rtol=1e-5, atol=1e-5
        )


def test_broadcast_input_is_slice() -> None:
    """Broadcasts a slice of a tensor on the root GPU."""
    if accelerator_count() < NUM_GPUS:
        pytest.skip(f"Test requires {NUM_GPUS} GPUs")

    gpus = [DeviceRef.GPU(i) for i in range(NUM_GPUS)]
    signals = Signals(devices=gpus)
    input_types = [
        TensorType(DType.float32, [1, 3 * DIM], device=gpus[0])
    ] + list(signals.input_types())
    with Graph("broadcast_slice_input", input_types=input_types) as graph:
        source = graph.inputs[0].tensor
        signal_buffers = [inp.buffer for inp in graph.inputs[1:]]
        graph.output(
            *ops.distributed_broadcast(source[:, DIM : 2 * DIM], signal_buffers)
        )

    session, devices = _session()
    compiled = session.load(graph)

    source_np = (
        np.random.default_rng(0)
        .standard_normal((1, 3 * DIM))
        .astype(np.float32)
    )
    outputs = compiled.execute(
        Buffer.from_numpy(source_np).to(devices[0]), *signals.buffers()
    )

    for output, device in zip(outputs, devices, strict=True):
        assert isinstance(output, Buffer)
        assert output.device == device
        np.testing.assert_array_equal(
            output.to(CPU()).to_numpy(), source_np[:, DIM : 2 * DIM]
        )


def test_allgather_input_is_slice() -> None:
    """Gathers a slice of a tensor on each GPU."""
    if accelerator_count() < NUM_GPUS:
        pytest.skip(f"Test requires {NUM_GPUS} GPUs")

    gpus = [DeviceRef.GPU(i) for i in range(NUM_GPUS)]
    signals = Signals(devices=gpus)
    tensor_types = [
        TensorType(DType.float32, [1, 3 * DIM], device=d) for d in gpus
    ]
    input_types = tensor_types + list(signals.input_types())
    with Graph("allgather_slice_input", input_types=input_types) as graph:
        sources = [inp.tensor for inp in graph.inputs[:NUM_GPUS]]
        signal_buffers = [inp.buffer for inp in graph.inputs[NUM_GPUS:]]
        graph.output(
            *ops.allgather(
                [source[:, DIM : 2 * DIM] for source in sources],
                signal_buffers,
            )
        )

    session, devices = _session()
    compiled = session.load(graph)

    sources_np = (
        np.random.default_rng(0)
        .standard_normal((NUM_GPUS, 1, 3 * DIM))
        .astype(np.float32)
    )
    outputs = compiled.execute(
        *(
            Buffer.from_numpy(sources_np[i]).to(d)
            for i, d in enumerate(devices)
        ),
        *signals.buffers(),
    )

    expected = np.concatenate(sources_np[:, :, DIM : 2 * DIM])
    for output, device in zip(outputs, devices, strict=True):
        assert isinstance(output, Buffer)
        assert output.device == device
        np.testing.assert_array_equal(output.to(CPU()).to_numpy(), expected)
