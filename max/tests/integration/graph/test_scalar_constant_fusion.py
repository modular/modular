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
"""A scalar constant broadcast into a kernel is inlined as a literal.

The graph compiler writes the constant into the generated kernel rather than
reading a materialized tensor: in an elementwise body, a prologue, an epilogue
and on its own. Fractional values and -inf have no plain literal form, so they
take other emission paths.
"""

from __future__ import annotations

import numpy as np
import pytest
from fusion_utils import run_and_verify_fusion
from max.driver import accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_DEVICES = [
    DeviceRef.CPU(),
    pytest.param(
        DeviceRef.GPU(),
        marks=pytest.mark.skipif(accelerator_count() == 0, reason="no GPU"),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_elementwise_with_scalar_constants(
    session: InferenceSession, device: DeviceRef
) -> None:
    with Graph(
        "scalar_constants_elementwise",
        input_types=[TensorType(DType.float32, [2, 2], device=device)],
    ) as graph:
        (x,) = (v.tensor for v in graph.inputs)
        graph.output(x + 0.5, x + float("-inf"), 2.0 - x)

    x_np = np.arange(4, dtype=np.float32).reshape(2, 2)
    fractional, negative_infinity, subtrahend = run_and_verify_fusion(
        session, graph, x_np
    )
    np.testing.assert_array_equal(fractional, x_np + 0.5)
    np.testing.assert_array_equal(
        negative_infinity, np.full_like(x_np, -np.inf)
    )
    np.testing.assert_array_equal(subtrahend, 2.0 - x_np)


@pytest.mark.parametrize("device", _DEVICES)
def test_broadcast_scalar_constant(
    session: InferenceSession, device: DeviceRef
) -> None:
    # A run-time shape keeps constant folding from computing the broadcast at
    # compile time, so a generated kernel must write the constant.
    with Graph(
        "broadcast_scalar_constant",
        input_types=[TensorType(DType.float32, [2, "n"], device=device)],
    ) as graph:
        (x,) = (v.tensor for v in graph.inputs)
        graph.output(
            ops.constant(7.5, DType.float32, device=device).broadcast_to(
                x.shape
            )
        )

    (out,) = run_and_verify_fusion(
        session, graph, np.zeros((2, 3), dtype=np.float32)
    )
    np.testing.assert_array_equal(out, np.full((2, 3), 7.5, dtype=np.float32))


@pytest.mark.parametrize("device", _DEVICES)
def test_scalar_constant_in_prologue(
    session: InferenceSession, device: DeviceRef
) -> None:
    with Graph(
        "scalar_constant_in_gather_prologue",
        input_types=[
            TensorType(DType.float32, [2, 3], device=device),
            TensorType(DType.int32, [2], device=device),
        ],
    ) as graph:
        x, indices = (v.tensor for v in graph.inputs)
        graph.output(ops.gather(x * 0.5, indices, axis=0))

    x_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices_np = np.array([1, 1], dtype=np.int32)
    (out,) = run_and_verify_fusion(
        session, graph, x_np, indices_np, fused=r"mo\.mul.*mo\.gather"
    )
    np.testing.assert_array_equal(out, (x_np * 0.5)[indices_np])


@pytest.mark.parametrize("device", _DEVICES)
def test_scalar_constant_in_matmul_epilogue(
    session: InferenceSession, device: DeviceRef
) -> None:
    with Graph(
        "scalar_constant_in_matmul_epilogue",
        input_types=[
            TensorType(DType.float32, [5, 4], device=device),
            TensorType(DType.float32, [4, 4], device=device),
        ],
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(ops.matmul(a, b) * 0.25)

    rng = np.random.default_rng(0)
    a_np = rng.standard_normal([5, 4]).astype(np.float32)
    b_np = rng.standard_normal([4, 4]).astype(np.float32)
    (out,) = run_and_verify_fusion(
        session, graph, a_np, b_np, fused=r"mo\.matmul.*mo\.mul"
    )
    np.testing.assert_allclose(out, (a_np @ b_np) * 0.25, rtol=1e-5, atol=1e-5)
