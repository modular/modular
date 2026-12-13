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

import platform

import numpy as np
import pytest
from max.driver import Buffer
from max.dtype import DType
from max.engine.api import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


@pytest.mark.parametrize(
    "dtype", [DType.float64, DType.float32, DType.bfloat16]
)
def test_random_uniform(session: InferenceSession, dtype: DType) -> None:
    if dtype == DType.bfloat16 and platform.machine() in ["arm64", "aarch64"]:
        pytest.skip("BF16 is not supported on ARM CPU architecture")

    tensor_type = TensorType(dtype, [10, 10], device=DeviceRef.CPU())

    with Graph(
        "random_uniform",
        input_types=[],
    ) as graph:
        ops.random.set_seed(0)

        lower_bound = ops.constant(0.0, dtype, device=DeviceRef.CPU())
        upper_bound = ops.constant(1.0, dtype, device=DeviceRef.CPU())

        output = ops.random.uniform(tensor_type, (lower_bound, upper_bound))

        # Convert back to f32 since numpy does not support bf16
        if dtype == DType.bfloat16:
            output = ops.cast(output, DType.float32)

        graph.output(output)

    model = session.load(graph)
    result = model.execute()[0]
    assert isinstance(result, Buffer)
    array = result.to_numpy()
    assert (array >= 0.0).all() and (array <= 1.0).all()


def test_random_gaussian_and_integer_uniform(session: InferenceSession) -> None:
    """Checks `mo.random.normal` and an integer `mo.random.uniform` on the CPU.

    Integer bounds are half-open, so every value falls in `[1, 12)`.
    """
    with Graph("random_gaussian_and_integer_uniform", input_types=[]) as graph:
        ops.random.set_seed(2)
        graph.output(
            ops.random.gaussian(
                TensorType(DType.float32, [1, 1, 7, 8], device=DeviceRef.CPU()),
                mean=3.0,
                std=1.0,
            ),
            ops.random.uniform(
                TensorType(DType.int64, [1000], device=DeviceRef.CPU()),
                (1, 12),
            ),
        )

    gaussian, integers = session.load(graph).execute()
    assert isinstance(gaussian, Buffer)
    assert isinstance(integers, Buffer)
    gaussian_np = gaussian.to_numpy()
    integers_np = integers.to_numpy()

    assert gaussian_np.shape == (1, 1, 7, 8)
    assert np.isfinite(gaussian_np).all()
    # The sample mean of 56 draws has a standard error of 0.13.
    assert abs(gaussian_np.mean() - 3.0) < 1.0
    assert len(np.unique(gaussian_np)) > 1

    assert integers_np.dtype == np.int64
    assert ((integers_np >= 1) & (integers_np < 12)).all()
    assert len(np.unique(integers_np)) > 1
