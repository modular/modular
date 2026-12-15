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
"""Tests for the functional full op on QAIC."""

import max.functional as F
import numpy as np
from max import _interpreter
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor
from max.tensor import realization_context as rc


class _Full(Module[[], Tensor]):
    def __init__(self, device: Accelerator, shape: tuple[int, ...]) -> None:
        self.device = device
        self.shape = shape

    def forward(self) -> Tensor:
        return F.full(
            self.shape, -3.25, dtype=DType.float16, device=self.device
        )


def _assert_eager_matches_compiled(shape: tuple[int, ...]) -> None:
    device = Accelerator(0)
    module = _Full(device, shape)
    expected = np.full(shape, -3.25, dtype=np.float16)

    compiled = module.compile()
    compiled_out = compiled()
    compiled_np = np.from_dlpack(compiled_out.to(CPU()))

    ctx = rc.LazyRealizationContext()
    with ctx, rc.realization_context(ctx):
        eager_out = module()
        outputs, graph = ctx.finalize_graph()
    assert _interpreter.can_execute(graph), (
        "the interpreter must serve the eager arm"
    )
    inputs = [
        ctx.sources[inp._mlir_value].driver_tensor for inp in graph.inputs
    ]
    results = _interpreter.execute(graph, inputs)
    index = {id(tensor): i for i, tensor in enumerate(outputs)}
    buffer = results[index[id(eager_out)]]
    assert isinstance(buffer, Buffer)
    eager_np = np.from_dlpack(Tensor(storage=buffer).to(CPU()))

    np.testing.assert_equal(compiled_np, expected)
    np.testing.assert_equal(eager_np, expected)
    np.testing.assert_equal(eager_np, compiled_np)


def test_modulev3_full_eager_matches_compiled() -> None:
    """Tests the small full whose constant broadcast can be folded."""
    _assert_eager_matches_compiled((2, 3))


def test_modulev3_full_unfolded_broadcast_matches_compiled() -> None:
    """Tests a larger full whose broadcast remains for device lowering."""
    # 16x16 fp16 output is larger than GraphCompiler's 100-byte constant-fold
    # budget, so this exercises the static-broadcast lowering path.
    _assert_eager_matches_compiled((16, 16))
