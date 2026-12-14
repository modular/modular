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

from typing import cast

import numpy as np
import pytest
import torch
from max.driver import Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Dim, Graph, TensorType, ops

_DEVICES = [
    DeviceRef.CPU(),
    pytest.param(
        DeviceRef.GPU(),
        marks=pytest.mark.skipif(accelerator_count() == 0, reason="no GPU"),
    ),
]


@pytest.mark.parametrize(
    ("input_shape", "ascending"),
    [
        ((5,), True),
        ((4,), True),
        ((2,), True),
        ((6,), False),
        ((3,), False),
    ],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_argsort_execution(
    session: InferenceSession,
    device: DeviceRef,
    input_shape: tuple[int, ...],
    ascending: bool,
) -> None:
    """Tests end-to-end argsort lowering and execution against torch.argsort."""
    graph = Graph(
        "argsort_test",
        forward=lambda x: ops.argsort(x, ascending=ascending),
        input_types=[
            TensorType(
                DType.float32,
                shape=[Dim("n")],
                device=device,
            )
        ],
    )

    # Compile and execute the graph.
    model = session.load(graph)

    # Generate random input data.
    np_input = np.random.randn(*input_shape).astype(np.float32)
    torch_input = torch.from_numpy(np_input)

    # Execute MAX model.
    max_indices = model.execute(
        Buffer.from_numpy(np_input).to(model.input_devices[0])
    )[0]

    # Get torch reference results.
    torch_indices = torch.argsort(
        torch_input,
        descending=not ascending,
    )

    # For indices verification, check that gathered values match.
    # This handles potential index ordering differences when sorted=False
    # (once this test supports that).
    np.testing.assert_array_equal(
        cast(Buffer, max_indices).to_numpy(),
        torch_indices.numpy(),
    )
