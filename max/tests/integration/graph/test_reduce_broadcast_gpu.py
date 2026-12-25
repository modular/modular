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
"""Executes reductions over a broadcast axis of symbolic length on the GPU."""

from __future__ import annotations

import numpy as np
from fusion_utils import execute
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


def test_sum_of_broadcast_symbolic_axis(session: InferenceSession) -> None:
    """Sums over a broadcast axis whose length is only known at run time."""
    device = DeviceRef.GPU()
    with Graph(
        "sum_of_broadcast",
        input_types=[
            TensorType(DType.float32, ["batch", "seq"], device=device),
            TensorType(DType.float32, ["batch", 1], device=device),
        ],
    ) as graph:
        x, scale = (v.tensor for v in graph.inputs)
        one = ops.constant(1.0, DType.float32, device=device)
        ones = ops.broadcast_to(one, x.shape)
        graph.output(
            ops.sum(ones, axis=-1),
            ops.sum(ops.broadcast_to(scale, x.shape), axis=-1),
        )
    model = session.load(graph)

    scale_np = np.array([[0.5], [2.0], [-3.0]], dtype=np.float32)
    for seq in (1, 42):
        x_np = np.zeros((3, seq), dtype=np.float32)
        count, scaled = execute(model, x_np, scale_np)
        np.testing.assert_array_equal(count, np.full((3, 1), seq, np.float32))
        np.testing.assert_array_equal(scaled, scale_np * seq)
