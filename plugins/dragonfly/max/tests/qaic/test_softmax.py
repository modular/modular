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
"""Softmax tests on Dragonfly."""

import max.functional as F
import numpy as np
from max import _interpreter
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.tensor import TensorType


class _Softmax(Module[[Tensor], Tensor]):
    def forward(self, x: Tensor) -> Tensor:
        return F.softmax(x, axis=-1)


def _reference(x: np.ndarray) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    x_f32 -= x_f32.max(axis=-1, keepdims=True)
    exp = np.exp(x_f32)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float16)


def test_modulev3_softmax_eager_matches_compiled() -> None:
    """Runs FP16 softmax through Module V3 eager and compiled execution."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=1)
    x_np = rng.standard_normal((8, 8)).astype(np.float16)
    expected = _reference(x_np)
    module = _Softmax()

    compiled = module.compile(
        TensorType(dtype=DType.float16, shape=x_np.shape, device=dev)
    )
    compiled_out = compiled(Tensor.from_dlpack(x_np).to(dev))
    compiled_np = np.from_dlpack(compiled_out.to(CPU()))

    ctx = rc.LazyRealizationContext()
    with ctx, rc.realization_context(ctx):
        eager_out = module(Tensor.from_dlpack(x_np).to(dev))
        outputs, graph = ctx.finalize_graph()
    # The eager arm must be interpreted, not compiled: run it through the
    # interpreter so a missing Dragonfly interpreter softmax fails here.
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

    np.testing.assert_allclose(compiled_np, expected, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(eager_np, expected, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(eager_np, compiled_np, rtol=1e-2, atol=2e-2)
