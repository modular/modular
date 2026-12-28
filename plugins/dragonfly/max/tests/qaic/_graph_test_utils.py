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
"""Shared graph-model helpers for Dragonfly tests."""

from typing import Any

from max.driver import CPU, Buffer, Device
from max.engine import InferenceSession, Model
from max.graph import Graph
from numpy.typing import NDArray


def load_model(
    graph: Graph, dev: Device, *, host_values: bool = False
) -> Model:
    """Compiles a graph into a model on one device.

    Args:
        graph: The graph to compile.
        dev: The accelerator that holds the graph's device values.
        host_values: Whether the graph also holds host values, such as a
            `shape_to_tensor` result. The session then owns the CPU as well.

    Returns:
        The loaded model.
    """
    devices = [CPU(), dev] if host_values else [dev]
    return InferenceSession(devices=devices).load(graph)


def to_device(dev: Device, *arrays: NDArray[Any]) -> list[Buffer]:
    """Copies NumPy arrays to a device.

    Args:
        dev: The device to copy to.
        *arrays: The arrays to copy.

    Returns:
        One buffer per array, in order. A caller that wants to read back a
        buffer the model mutates in place keeps its handle.
    """
    return [Buffer.from_numpy(array).to(dev) for array in arrays]


def execute(model: Model, *buffers: Buffer) -> list[NDArray[Any]]:
    """Executes a model and reads its outputs back as NumPy arrays.

    Args:
        model: The model to execute.
        *buffers: The input buffers, one per graph input.

    Returns:
        One array per graph output, in order.
    """
    results = []
    for output in model.execute(*buffers):
        assert isinstance(output, Buffer)
        results.append(output.to_numpy())
    return results
