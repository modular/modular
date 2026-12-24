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
"""Exercise 3: a dragonfly custom op in Mojo. Instructions: ex3_custom_op.md.

The kernels live in `ex3_kernels/bias_gelu.mojo`.

Run: ./bazelw test //plugins/dragonfly/examples/max-exercises:test_ex3_custom_op
"""

from __future__ import annotations

from pathlib import Path

from max.driver import Device
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, ops

KERNELS_DIR = Path(__file__).resolve().parent / "ex3_kernels"


def build_custom_op_graph(device: Device, op_name: str, cols: int) -> Graph:
    """Returns a graph that applies custom op `op_name` to `(x, bias)`.

    `x` is fp16 `["rows", cols]` and `bias` is fp16 `[cols]`; the op returns a
    tensor of `x`'s type. The op's kernels come from `KERNELS_DIR`.
    """
    # TODO(ex3.1): Build the graph around `ops.custom()`.
    raise NotImplementedError("ex3.1: build_custom_op_graph")


# Unused until you fill in the TODOs; listed so the imports you need are here.
_ = (DType, DeviceRef, TensorType, ops)
