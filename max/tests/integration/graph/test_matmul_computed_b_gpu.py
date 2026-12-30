# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Runs a matmul on the GPU with a B operand that the graph calculates.

`test_matmul_cpu.py` has the same test targeting CPU.
"""

from __future__ import annotations

import numpy as np
from fusion_utils import execute, load_and_verify_fusion
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


def test_matmul_computed_b_through_transpose(
    session: InferenceSession,
) -> None:
    """A matmul reads a B that the graph computes through its transpose, with
    no transpose kernel."""
    m, k, n = 8, 256, 128
    with Graph(
        "matmul_computed_transposed_b",
        input_types=[
            TensorType(DType.float16, [m, k], device=DeviceRef.GPU()),
            TensorType(DType.float16, [n, k], device=DeviceRef.GPU()),
        ],
    ) as graph:
        x, w = (v.tensor for v in graph.inputs)
        graph.output(x @ ops.transpose(w * w, 0, 1))

    model = load_and_verify_fusion(session, graph, r"mo\.matmul")
    assert not any("mo.transpose" in s for s in model.kernel_summaries), (
        model.kernel_summaries
    )
    # Values in {-1, 0, 1} keep the float16 matmul exact: each output is a sum
    # of at most k = 256 terms of magnitude 1.
    rng = np.random.default_rng(0)
    x_np = rng.integers(-1, 2, (m, k)).astype(np.float16)
    w_np = rng.integers(-1, 2, (n, k)).astype(np.float16)
    (out,) = execute(model, x_np, w_np)
    ref = x_np.astype(np.float32) @ (w_np.astype(np.float32) ** 2).T
    np.testing.assert_array_equal(out, ref)
