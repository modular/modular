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
"""Hy4-flash gated MLP: the dense layer 0 and the shared expert."""

from __future__ import annotations

from max import functional as F
from max.nn import Linear, Module
from max.nn.common_layers.linear import col_parallel, row_parallel
from max.tensor import Tensor

__all__ = ["HYV4FlashMLP"]


class HYV4FlashMLP(Module[[Tensor], Tensor]):
    """``down(silu(gate(x)) * up(x))``, unclamped.

    Only the routed experts clamp their SwiGLU.

    Args:
        hidden_dim: The input and output width.
        feed_forward_length: The intermediate width.
    """

    def __init__(self, hidden_dim: int, feed_forward_length: int) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden_dim, feed_forward_length, bias=False)
        self.up_proj = Linear(hidden_dim, feed_forward_length, bias=False)
        self.down_proj = Linear(feed_forward_length, hidden_dim, bias=False)

    def shard(self) -> None:
        """Splits the intermediate width over the mesh (tensor parallel).

        ``gate_proj`` and ``up_proj`` split by row and ``down_proj`` along
        its input, so :meth:`partial` returns per-device sums.
        """
        col_parallel(self.gate_proj)
        col_parallel(self.up_proj)
        row_parallel(self.down_proj)

    def partial(self, x: Tensor) -> Tensor:
        """Returns the output, unreduced (``Partial``) once sharded."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward(self, x: Tensor) -> Tensor:
        """Runs the SwiGLU feed-forward over ``x``."""
        out = self.partial(x)
        return F.allreduce_sum(out) if out.mesh.num_devices > 1 else out
