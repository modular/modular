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
"""Exports a GPU MEF that multiplies an 8192 x 8192 float32 matrix by
itself ``CHAIN`` times in one launch.

Fed a matrix of ones, every output element is exactly 8192. The chain keeps
the device busy far longer than the host takes to enqueue the launch, so an
unordered copy reads the output early.

Usage: ``gen_ordering_matmul_mef.py <out.mef>``. ``N`` must match ``N`` in
``max/mach/crates/engine-rt/src/driver/gpu_tests.rs``.
"""

import sys

from max.driver import Accelerator
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType

N = 8192
CHAIN = 32


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} <out.mef>")
    matrix = TensorType(DType.float32, (N, N), device=DeviceRef.GPU())
    with Graph("ordering_matmul", input_types=(matrix,)) as graph:
        x = graph.inputs[0].tensor
        y = x
        for _ in range(CHAIN - 1):
            y = (y @ x) / float(N)
        graph.output(y @ x)
    session = InferenceSession(devices=[Accelerator()])
    session.compile(graph).export_mef(sys.argv[1])


if __name__ == "__main__":
    main()
