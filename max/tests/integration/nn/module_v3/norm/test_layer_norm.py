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
"""Tests for max.nn.norm.layer_norm."""

from __future__ import annotations

import numpy as np
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.norm import LayerNorm
from max.tensor.sharding import DeviceMesh, Replicated


def test_without_affine_params_normalizes_on_the_input_mesh() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    values = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 4.0, 4.0]], np.float32)
    x = F.constant(values, DType.float32, device=mesh)

    out = LayerNorm(4, elementwise_affine=False)(x)

    assert out.mesh == mesh
    assert out.placements == (Replicated(),)
    mean = values.mean(axis=-1, keepdims=True)
    std = np.sqrt(values.var(axis=-1, keepdims=True) + 1e-5)
    for shard in out.local_shards:
        np.testing.assert_allclose(
            shard.to_numpy(), (values - mean) / std, rtol=1e-5, atol=1e-5
        )
