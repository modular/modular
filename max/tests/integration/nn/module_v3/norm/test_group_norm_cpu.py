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
"""CPU tests for max.nn.norm.group_norm; the GPU ones are in test_group_norm.py."""

from __future__ import annotations

import numpy as np
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.norm import GroupNorm
from max.tensor.sharding import DeviceMesh


def test_without_affine_params_normalizes_on_the_input_mesh() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    values = np.arange(16, dtype=np.float32).reshape(1, 4, 4) ** 2
    x = F.constant(values, DType.float32, device=mesh)

    out = GroupNorm(2, 4, affine=False)(x)

    assert out.mesh == mesh
    groups = values.reshape(1, 2, -1)
    mean = groups.mean(axis=-1, keepdims=True)
    std = np.sqrt(groups.var(axis=-1, keepdims=True) + 1e-5)
    expected = ((groups - mean) / std).reshape(values.shape)
    for shard in out.local_shards:
        np.testing.assert_allclose(
            shard.to_numpy(), expected, rtol=1e-5, atol=1e-5
        )
