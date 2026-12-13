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
"""Checks the run-time shape check of a store into a buffer slice.

The slice extents depend on a step known only at run time, so the graph
compiler cannot check the stored tensor's shape; the kernel must.
"""

import numpy as np
import pytest
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops


def test_store_slice_shape_mismatch_raises(session: InferenceSession) -> None:
    device = DeviceRef.CPU()
    with Graph(
        "store_slice_shape_mismatch",
        input_types=[
            BufferType(DType.float32, [5, 5], device=device),
            TensorType(DType.float32, ["d0", "d1"], device=device),
            TensorType(DType.int64, [2], device=device),
        ],
    ) as graph:
        buffer = graph.inputs[0].buffer
        value, step = (v.tensor for v in graph.inputs[1:])
        ops.buffer_store_slice(
            buffer,
            value,
            [(slice(0, 5, step[0]), "d0"), (slice(0, 5, step[1]), "d1")],
        )
        graph.output()

    model = session.load(graph)
    # A step of 2 over 5 elements selects 3, not the 5 the value holds.
    with pytest.raises(
        RuntimeError,
        match=r"Shape mismatch for mo\.mutable\.store\.slice: expected"
        r" 'slice' operand to have shape: \(3, 3\) but got: \(5, 5\)",
    ):
        model.execute(
            Buffer.from_numpy(np.zeros((5, 5), dtype=np.float32)),
            Buffer.from_numpy(np.ones((5, 5), dtype=np.float32)),
            Buffer.from_numpy(np.array([2, 2], dtype=np.int64)),
        )
