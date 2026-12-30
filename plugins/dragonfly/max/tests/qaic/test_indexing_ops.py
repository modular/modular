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
"""Tests indexing ops in eager and compiled modes on Dragonfly."""

from math import prod

import max.functional as F
import numpy as np
import pytest
from _module_test_utils import run_compiled, run_eager
from max.driver import CPU
from max.nn import Module
from max.tensor import Tensor
from numpy.typing import NDArray

_CASES = [
    pytest.param((8, 1), 1, id="2d"),
    pytest.param((5, 1, 67), -2, id="3d-negative-axis"),
    pytest.param((2, 8, 1, 8), -2, id="4d-negative-axis"),
]


class _Squeeze(Module[[Tensor], Tensor]):
    def __init__(self, axis: int) -> None:
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return F.squeeze(x, self.axis)


def _inputs(
    shape: tuple[int, ...], dtype: type[np.float16] | type[np.float32]
) -> NDArray[np.float16 | np.float32]:
    return np.arange(prod(shape), dtype=dtype).reshape(shape)


def _assert_matches_reference(
    actual: NDArray[np.generic],
    expected: NDArray[np.generic],
) -> None:
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape, axis", _CASES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_squeeze_eager_matches_compiled(
    shape: tuple[int, ...],
    axis: int,
    dtype: type[np.float16] | type[np.float32],
) -> None:
    """Compares eager and compiled outputs against NumPy."""
    input_data = _inputs(shape, dtype)
    expected = np.squeeze(input_data, axis=axis)
    module = _Squeeze(axis)

    compiled_out = run_compiled(module, Tensor.from_dlpack(input_data))
    compiled_np = np.from_dlpack(compiled_out.to(CPU()))

    eager_out = run_eager(module, Tensor.from_dlpack(input_data))
    eager_np = np.from_dlpack(eager_out.to(CPU()))

    _assert_matches_reference(compiled_np, expected)
    _assert_matches_reference(eager_np, expected)
