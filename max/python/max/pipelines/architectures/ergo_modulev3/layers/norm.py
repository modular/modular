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
"""Ergo's float32 RMSNorm."""

from __future__ import annotations

from max.dtype import DType
from max.nn import Module
from max.nn.norm.rms_norm import rms_norm
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping


def float32_rms_norm(x: Tensor, eps: float) -> Tensor:
    """Normalizes ``x`` over its last axis in float32, with no scale."""
    ones = Tensor.ones(
        [x.shape[-1]],
        dtype=DType.float32,
        device=DeviceMapping.replicated(x.mesh),
    )
    return rms_norm(x.cast(DType.float32), ones, eps)


class ErgoRMSNorm(Module[[Tensor], Tensor]):
    """RMSNorm with a float32 scale, applied in float32.

    The output rounds once, to the input's dtype.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = Tensor.ones([dim], dtype=DType.float32)
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized over its last axis."""
        return rms_norm(x.cast(DType.float32), self.weight, self.eps).cast(
            x.dtype
        )
