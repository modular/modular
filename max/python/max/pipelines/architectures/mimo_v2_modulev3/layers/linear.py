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
"""A biased projection that rounds once, shared by MiMo-V2's towers."""

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor


# TODO(MAX-1401): max.nn.Linear rounds a biased bf16 projection twice, once
# after the product and once after the bias. Remove this helper once the
# shared Linear adds its bias before its one rounding.
class BiasedLinear(Module[[Tensor], Tensor]):
    """A biased projection that adds its bias before its one rounding.

    Torch's bf16 ``nn.Linear`` adds the bias in its GEMM epilogue. The shared
    ``Linear`` rounds the product before it adds the bias, so it rounds
    twice.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        self.weight = Tensor.zeros([out_dim, in_dim])
        self.bias = Tensor.zeros([out_dim])

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x @ weight.T + bias``, rounded once."""
        x = x.cast(self.weight.dtype)
        out = F.matmul(x, self.weight.T, out_dtype=DType.float32)
        return (out + self.bias.cast(DType.float32)).cast(self.weight.dtype)
