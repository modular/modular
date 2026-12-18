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
"""Exports a GPU MEF whose graph waits on a host completion flag, then copies
a host buffer to the device and returns it.

The wait is the grammar-bitmask gate the spec executors capture: a captured
graph keeps the flag and value its payload held at capture, so every replay
waits for that same value.

Inputs, in slot order:

- ``payload``: CPU ``int64[2]``, ``[flag graph handle, value]``.
- ``host``: CPU ``int32[N]``, read after the wait.
- ``scratch``: GPU ``int32[N]``, the copy's destination and the output.

Usage: ``gen_gated_wait_mef.py <out.mef>``. ``N`` must match ``N`` in
``max/mach/crates/engine-rt/src/runtime_bridge/gated_graph_gpu_tests.rs``.
"""

import sys

from max.driver import Accelerator
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

N = 4096


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} <out.mef>")
    gpu = DeviceRef.GPU()
    cpu = DeviceRef.CPU()
    with Graph(
        "gated_wait",
        input_types=(
            BufferType(DType.int64, (2,), device=cpu),
            TensorType(DType.int32, (N,), device=cpu),
            BufferType(DType.int32, (N,), device=gpu),
        ),
    ) as graph:
        payload = graph.inputs[0].buffer
        host = graph.inputs[1].tensor
        scratch = graph.inputs[2].buffer
        # `scratch` as a mutated operand orders the copy after the wait.
        ops.inplace_custom(
            "runtime.wait_host_value_with_dep",
            device=gpu,
            values=[payload, scratch],
            out_types=[],
        )
        ops.inplace_custom(
            "runtime.inplace_memcpy",
            device=gpu,
            values=[scratch, host],
            out_types=[],
            parameters={
                "DstDevice": gpu.device_type.value,
                "SrcDevice": cpu.device_type.value,
            },
        )
        graph.output(ops.buffer_load(scratch))
    session = InferenceSession(devices=[Accelerator()])
    session.compile(graph).export_mef(sys.argv[1])


if __name__ == "__main__":
    main()
