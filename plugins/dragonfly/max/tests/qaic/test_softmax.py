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
from _module_test_utils import run_compiled, run_eager
from max.driver import CPU
from max.nn import Module
from max.tensor import Tensor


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
    rng = np.random.default_rng(seed=1)
    x_np = rng.standard_normal((8, 8)).astype(np.float16)
    expected = _reference(x_np)
    module = _Softmax()

    compiled_out = run_compiled(module, Tensor.from_dlpack(x_np))
    compiled_np = np.from_dlpack(compiled_out.to(CPU()))

    eager_out = run_eager(module, Tensor.from_dlpack(x_np))
    eager_np = np.from_dlpack(eager_out.to(CPU()))

    np.testing.assert_allclose(compiled_np, expected, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(eager_np, expected, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(eager_np, compiled_np, rtol=1e-2, atol=2e-2)
