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
"""Exercise 2: the dragonfly kernel library. Instructions: ex2_dragonfly_kernels.md.

Run: ./bazelw test //plugins/dragonfly/examples/max-exercises:test_ex2_dragonfly_kernels
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from max.driver import Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, Weight, ops


def build_linear_graph(device: Device, in_dim: int, out_dim: int) -> Graph:
    """Returns a graph computing `x @ weight.T + bias`.

    `x` is fp16 `["tokens", in_dim]`. The parameters are fp16 weights named
    `linear.weight` (`[out_dim, in_dim]`) and `linear.bias` (`[out_dim]`).
    """
    # TODO(ex2.1): Build the graph with the dragonfly kernel library attached.
    raise NotImplementedError("ex2.1: build_linear_graph")


def compile_with_weights(
    graph: Graph, device: Device, weights: Mapping[str, np.ndarray]
) -> Model:
    """Compiles `graph` for `device`, binding each `Weight` by name."""
    session = InferenceSession(devices=[device])
    return session.load(graph, weights_registry=weights)


def build_residual_mlp_graph(
    device: Device, dim: int, hidden: int, eps: float = 1e-5
) -> Graph:
    """Returns a graph computing a pre-norm residual MLP.

    `y = x + c_proj(gelu_tanh(c_fc(layer_norm(x))))`, with `x` fp16
    `["tokens", dim]`. Weights, all fp16:

    - `ln.weight`, `ln.bias`: `[dim]`
    - `c_fc.weight`: `[hidden, dim]`, `c_fc.bias`: `[hidden]`
    - `c_proj.weight`: `[dim, hidden]`, `c_proj.bias`: `[dim]`
    """
    # TODO(ex2.2): Build the graph.
    raise NotImplementedError("ex2.2: build_residual_mlp_graph")


# Unused until you fill in the TODOs; listed so the imports you need are here.
_ = (DType, DeviceRef, TensorType, Weight, ops)
