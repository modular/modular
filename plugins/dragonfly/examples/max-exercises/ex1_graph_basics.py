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
"""Exercise 1: graphs, devices, and buffers. Instructions: ex1_graph_basics.md.

Run: ./bazelw test //plugins/dragonfly/examples/max-exercises:test_ex1_graph_basics
"""

from __future__ import annotations

import numpy as np
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops


def build_axpy_graph(device: Device, n: int, alpha: float) -> Graph:
    """Returns a graph computing `alpha * x + y`.

    Inputs `x` and `y` are fp16 vectors of length `n` on `device`; the single
    output has the same type. `alpha` is baked into the graph as a constant.
    """
    # TODO(ex1.1): Build the graph.
    raise NotImplementedError("ex1.1: build_axpy_graph")


def compile_graph(graph: Graph, device: Device) -> Model:
    """Compiles `graph` into a runnable model on `device`."""
    # TODO(ex1.2): Compile the graph.
    raise NotImplementedError("ex1.2: compile_graph")


def run_on_device(model: Model, *inputs: np.ndarray) -> list[np.ndarray]:
    """Copies `inputs` to the model's devices, runs it, and returns numpy."""
    # TODO(ex1.3): Move inputs to the device, execute, copy outputs back.
    raise NotImplementedError("ex1.3: run_on_device")


def build_bias_gelu_graph(device: Device, dtype: DType, cols: int) -> Graph:
    """Returns a graph computing `gelu_tanh(x + bias)`.

    `x` has shape `["rows", cols]`, with a symbolic row count so one compiled
    model serves any number of rows. `bias` has shape `[cols]`. Both use
    `dtype` and live on `device`.
    """
    # TODO(ex1.4): Build the graph with a symbolic dimension.
    raise NotImplementedError("ex1.4: build_bias_gelu_graph")


# Unused until you fill in the TODOs; listed so the imports you need are here.
_ = (Buffer, DeviceRef, InferenceSession, TensorType, ops)
