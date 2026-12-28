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
"""Checks for exercise 1."""

import numpy as np
import pytest
from common import gelu_tanh_reference, load_impl
from max.driver import Accelerator
from max.dtype import DType

ex1 = load_impl("ex1_graph_basics")


def test_axpy() -> None:
    dev = Accelerator(0)
    # Small and ragged: each of the 64 workers gets less than one vector.
    n, alpha = 1000, 0.5
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n).astype(np.float16)
    y = rng.standard_normal(n).astype(np.float16)

    model = ex1.compile_graph(ex1.build_axpy_graph(dev, n, alpha), dev)
    (out,) = ex1.run_on_device(model, x, y)

    assert out.shape == (n,) and out.dtype == np.float16
    expected = alpha * x.astype(np.float32) + y.astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [DType.float32, DType.float16])
def test_bias_gelu_symbolic_rows(dtype: DType) -> None:
    dev = Accelerator(0)
    cols = 256
    np_dtype = dtype.to_numpy()
    rng = np.random.default_rng(1)
    bias = rng.standard_normal(cols).astype(np_dtype)

    model = ex1.compile_graph(ex1.build_bias_gelu_graph(dev, dtype, cols), dev)
    # One compiled model, several row counts.
    for rows in (1, 7, 64):
        x = rng.uniform(-4, 4, (rows, cols)).astype(np_dtype)
        (out,) = ex1.run_on_device(model, x, bias)
        assert out.shape == (rows, cols)
        expected = gelu_tanh_reference(x.astype(np.float32) + bias)
        np.testing.assert_allclose(out, expected, rtol=1e-2, atol=2e-2)
