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
"""Reference solution for exercise 2."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from max.driver import Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, TensorValue, Weight, ops


def _linear(
    x: TensorValue, name: str, in_dim: int, out_dim: int, dev: DeviceRef
) -> TensorValue:
    w = Weight(f"{name}.weight", DType.float16, [out_dim, in_dim], device=dev)
    b = Weight(f"{name}.bias", DType.float16, [out_dim], device=dev)
    return x @ w.T + b


def build_linear_graph(device: Device, in_dim: int, out_dim: int) -> Graph:
    """Returns a graph computing `x @ weight.T + bias`."""
    dev = DeviceRef.from_device(device)
    x_type = TensorType(DType.float16, ["tokens", in_dim], device=dev)
    with Graph("linear", input_types=[x_type]) as graph:
        graph.output(
            _linear(graph.inputs[0].tensor, "linear", in_dim, out_dim, dev)
        )
    return graph


def compile_with_weights(
    graph: Graph, device: Device, weights: Mapping[str, np.ndarray]
) -> Model:
    """Compiles `graph` for `device`, binding each `Weight` by name."""
    session = InferenceSession(devices=[device])
    return session.load(graph, weights_registry=weights)


def build_residual_mlp_graph(
    device: Device, dim: int, hidden: int, eps: float = 1e-5
) -> Graph:
    """Returns a graph computing a pre-norm residual MLP."""
    dev = DeviceRef.from_device(device)
    x_type = TensorType(DType.float16, ["tokens", dim], device=dev)
    with Graph("residual_mlp", input_types=[x_type]) as graph:
        x = graph.inputs[0].tensor
        gamma = Weight("ln.weight", DType.float16, [dim], device=dev)
        beta = Weight("ln.bias", DType.float16, [dim], device=dev)
        h = ops.layer_norm(x, gamma, beta, epsilon=eps)
        h = ops.gelu(_linear(h, "c_fc", dim, hidden, dev), approximate="tanh")
        graph.output(x + _linear(h, "c_proj", hidden, dim, dev))
    return graph
