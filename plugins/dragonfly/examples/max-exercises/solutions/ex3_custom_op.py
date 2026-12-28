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
"""Reference solution for exercise 3."""

from __future__ import annotations

from pathlib import Path

from max.driver import Device
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, ops

KERNELS_DIR = Path(__file__).resolve().parent / "ex3_kernels"


def build_custom_op_graph(device: Device, op_name: str, cols: int) -> Graph:
    """Returns a graph that applies custom op `op_name` to `(x, bias)`."""
    dev = DeviceRef.from_device(device)
    x_type = TensorType(DType.float16, ["rows", cols], device=dev)
    bias_type = TensorType(DType.float16, [cols], device=dev)
    with Graph(
        op_name,
        input_types=[x_type, bias_type],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        x, bias = (v.tensor for v in graph.inputs)
        (out,) = ops.custom(
            name=op_name,
            device=dev,
            values=[x, bias],
            out_types=[x.type],
        )
        graph.output(out.tensor)
    return graph
