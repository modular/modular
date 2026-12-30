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
"""Checks for exercise 2."""

import numpy as np
from common import (
    gelu_tanh_reference,
    layer_norm_reference,
    load_impl,
    run_model,
    xavier_fp16,
)
from max.driver import Accelerator

ex2 = load_impl("ex2_dragonfly_kernels")


def test_linear() -> None:
    dev = Accelerator(0)
    in_dim, out_dim = 768, 2304
    rng = np.random.default_rng(0)
    weights = {
        "linear.weight": xavier_fp16(rng, (out_dim, in_dim)),
        "linear.bias": rng.standard_normal(out_dim).astype(np.float16),
    }
    model = ex2.compile_with_weights(
        ex2.build_linear_graph(dev, in_dim, out_dim), dev, weights
    )
    # The dragonfly matmul picks a different code path per row count; 1 token is the
    # decode GEMV path.
    for tokens in (1, 5, 64):
        x = rng.standard_normal((tokens, in_dim)).astype(np.float16)
        (out,) = run_model(model, x)
        expected = x.astype(np.float32) @ weights["linear.weight"].T.astype(
            np.float32
        ) + weights["linear.bias"].astype(np.float32)
        np.testing.assert_allclose(out, expected, rtol=2e-2, atol=2e-2)


def test_residual_mlp() -> None:
    dev = Accelerator(0)
    dim, hidden = 768, 3072
    rng = np.random.default_rng(1)
    weights = {
        "ln.weight": (1 + 0.1 * rng.standard_normal(dim)).astype(np.float16),
        "ln.bias": (0.1 * rng.standard_normal(dim)).astype(np.float16),
        "c_fc.weight": xavier_fp16(rng, (hidden, dim)),
        "c_fc.bias": (0.1 * rng.standard_normal(hidden)).astype(np.float16),
        "c_proj.weight": xavier_fp16(rng, (dim, hidden)),
        "c_proj.bias": (0.1 * rng.standard_normal(dim)).astype(np.float16),
    }
    model = ex2.compile_with_weights(
        ex2.build_residual_mlp_graph(dev, dim, hidden), dev, weights
    )
    x = rng.standard_normal((16, dim)).astype(np.float16)
    (out,) = run_model(model, x)

    w = {k: v.astype(np.float32) for k, v in weights.items()}
    h = layer_norm_reference(x, w["ln.weight"], w["ln.bias"])
    h = gelu_tanh_reference(h @ w["c_fc.weight"].T + w["c_fc.bias"])
    expected = x + (h @ w["c_proj.weight"].T + w["c_proj.bias"])
    np.testing.assert_allclose(out, expected, rtol=5e-2, atol=5e-2)
