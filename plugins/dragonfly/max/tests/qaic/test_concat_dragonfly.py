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
"""Numerical correctness of `mo.concat` on Dragonfly.

Dragonfly registers its own `mo.concat` (`qaic/concat.mojo`, a DMA copy). The graph
compiler lowers a concat to a fused view elsewhere, but must call Dragonfly's kernel
on Dragonfly; these tests run a concat alone and one feeding an elementwise
consumer, and compare against numpy.
"""

import max.functional as F
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Device, accelerator_count
from max.dtype import DType
from max.tensor import Tensor, default_device, default_dtype

_DEVICE_PARAMS = [pytest.param(CPU, id="cpu")]
if accelerator_count() > 0:
    _DEVICE_PARAMS.append(pytest.param(Accelerator, id="accel"))


@pytest.fixture(params=_DEVICE_PARAMS)
def device(request: pytest.FixtureRequest) -> Device:
    return request.param()


@pytest.mark.parametrize("axis", [0, 1])
def test_concat_matches_numpy(device: Device, axis: int) -> None:
    a_np = np.arange(4 * 8, dtype=np.float32).reshape(4, 8)
    b_np = -np.arange(4 * 8, dtype=np.float32).reshape(4, 8)

    with default_device(device), default_dtype(DType.float32):
        a = Tensor.from_dlpack(a_np).to(device)
        b = Tensor.from_dlpack(b_np).to(device)
        out = F.concat([a, b], axis=axis)
        result = np.from_dlpack(out.to(CPU()))

    np.testing.assert_array_equal(result, np.concatenate([a_np, b_np], axis))


def test_concat_feeding_add_matches_numpy(device: Device) -> None:
    a_np = np.arange(4 * 8, dtype=np.float32).reshape(4, 8)
    b_np = np.arange(4 * 16, dtype=np.float32).reshape(4, 16)
    c_np = np.ones((4, 24), dtype=np.float32)

    with default_device(device), default_dtype(DType.float32):
        a = Tensor.from_dlpack(a_np).to(device)
        b = Tensor.from_dlpack(b_np).to(device)
        c = Tensor.from_dlpack(c_np).to(device)
        out = F.concat([a, b], axis=1) + c
        result = np.from_dlpack(out.to(CPU()))

    np.testing.assert_array_equal(
        result, np.concatenate([a_np, b_np], axis=1) + c_np
    )
