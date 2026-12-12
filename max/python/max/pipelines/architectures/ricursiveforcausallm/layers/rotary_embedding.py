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
"""Identity rotary table used by Ripple's global NoPE layers."""

from __future__ import annotations

from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.tensor import Tensor


class NoPERotaryEmbedding(RotaryEmbedding):
    """RoPE with zeroed inverse frequencies: a no-op position basis.

    Full-attention layers in the hybrid stack pass through this class,
    so their cache geometry matches the sliding layers' rope-bearing
    heads while applying no rotation.
    """

    def _compute_inv_freqs(self) -> Tensor:
        return Tensor.zeros(
            [self.head_dim // 2], dtype=DType.float32, device=CPU()
        )
