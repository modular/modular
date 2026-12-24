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
"""NumPy comparisons for eager and compiled math operators on Dragonfly."""

from math import prod

import max.functional as F
import numpy as np
import pytest
from _module_test_utils import run_compiled, run_eager
from max.driver import CPU
from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor
from numpy.typing import NDArray


class _Tanh(Module[[Tensor], Tensor]):
    def forward(self, x: Tensor) -> Tensor:
        return F.tanh(x)


def _reference(x: NDArray[np.float16 | np.float32]) -> NDArray[np.float64]:
    return np.tanh(x.astype(np.float64))


def _inputs(
    shape: tuple[int, ...], dtype: DType
) -> NDArray[np.float16 | np.float32]:
    np_dtype = np.float16 if dtype == DType.float16 else np.float32
    x_np = np.linspace(-6, 6, prod(shape), dtype=np_dtype)
    # Exercise the near-zero shortcut, polynomial endpoints and saturation.
    boundaries = np.array(
        [
            -6,
            -5.01,
            -5,
            -4.01,
            -4,
            -3.99,
            -0.031,
            -0.03,
            -0.029,
            -0.0,
            0.0,
            0.029,
            0.03,
            0.031,
            3.99,
            4,
            4.01,
            5,
            5.01,
            6,
        ],
        dtype=np_dtype,
    )
    count = min(x_np.size, boundaries.size)
    x_np[:count] = boundaries[:count]
    x_np[-1] = -0.5
    return x_np.reshape(shape)


def _assert_matches_reference(
    actual: NDArray[np.float16 | np.float32],
    expected: NDArray[np.float64],
    x: NDArray[np.float16 | np.float32],
) -> None:
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    # FP16 rounds both the approximation and its output to half precision.
    tolerance = 2e-3 if x.dtype == np.float16 else 1e-4
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance, atol=tolerance, equal_nan=False
    )


@pytest.mark.parametrize("dtype", [DType.float16, DType.float32])
@pytest.mark.parametrize("shape", [(32,), (33,), (64,), (65,), (8, 128)])
def test_tanh_compiled(dtype: DType, shape: tuple[int, ...]) -> None:
    """Compares compiled outputs against NumPy."""
    x_np = _inputs(shape, dtype)
    expected = _reference(x_np)
    out = run_compiled(_Tanh(), Tensor.from_dlpack(x_np))
    actual = np.from_dlpack(out.to(CPU()))
    _assert_matches_reference(actual, expected, x_np)


@pytest.mark.parametrize("dtype", [DType.float16, DType.float32])
@pytest.mark.parametrize("shape", [(32,), (33,), (64,), (65,), (8, 128)])
def test_tanh_eager(dtype: DType, shape: tuple[int, ...]) -> None:
    """Compares interpreter outputs against NumPy."""
    x_np = _inputs(shape, dtype)
    expected = _reference(x_np)
    out = run_eager(_Tanh(), Tensor.from_dlpack(x_np))
    actual = np.from_dlpack(out.to(CPU()))
    _assert_matches_reference(actual, expected, x_np)
