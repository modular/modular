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
"""Reference solution for exercise 1."""

from __future__ import annotations

import numpy as np
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops


def build_axpy_graph(device: Device, n: int, alpha: float) -> Graph:
    """Returns a graph computing `alpha * x + y`."""
    dev = DeviceRef.from_device(device)
    vec = TensorType(DType.float16, [n], device=dev)
    with Graph("axpy", input_types=[vec, vec]) as graph:
        x, y = (v.tensor for v in graph.inputs)
        a = ops.constant(alpha, dtype=DType.float16, device=dev)
        graph.output(a * x + y)
    return graph


def compile_graph(graph: Graph, device: Device) -> Model:
    """Compiles `graph` into a runnable model on `device`."""
    session = InferenceSession(devices=[device])
    return session.load(graph)


def run_on_device(model: Model, *inputs: np.ndarray) -> list[np.ndarray]:
    """Copies `inputs` to the model's devices, runs it, and returns numpy."""
    buffers = [
        Buffer.from_numpy(x).to(dev)
        for x, dev in zip(inputs, model.input_devices, strict=True)
    ]
    return [out.to_numpy() for out in model.execute(*buffers)]


def build_bias_gelu_graph(device: Device, dtype: DType, cols: int) -> Graph:
    """Returns a graph computing `gelu_tanh(x + bias)`."""
    dev = DeviceRef.from_device(device)
    x_type = TensorType(dtype, ["rows", cols], device=dev)
    bias_type = TensorType(dtype, [cols], device=dev)
    with Graph("bias_gelu", input_types=[x_type, bias_type]) as graph:
        x, bias = (v.tensor for v in graph.inputs)
        graph.output(ops.gelu(x + bias, approximate="tanh"))
    return graph
