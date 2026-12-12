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
"""Ripple RMSNorm with multiply-before-cast rounding."""

from __future__ import annotations

from max.nn.norm import RMSNorm
from max.nn.norm.rms_norm import rms_norm
from max.tensor import Tensor


class RicursiveRMSNorm(RMSNorm):
    """RMSNorm with the multiply-before-cast order.

    Ripple's kernels multiply the residual scale in fp32 before the
    bf16 cast; the stock norm's cast-first order shifts activations.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Normalizes x with the multiply-before-cast order."""
        return rms_norm(x, self.weight, self.eps, multiply_before_cast=True)
