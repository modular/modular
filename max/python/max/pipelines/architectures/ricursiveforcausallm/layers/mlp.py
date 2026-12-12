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
"""Ripple clamped SwiGLU with optional packed NVFP4 projections."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.legacy.quant_config import QuantConfig
from max.tensor import Tensor


class RicursiveMLP(Module[[Tensor], Tensor]):
    """The decoder's SwiGLU MLP, with the clamp and fused gate-up."""

    def __init__(
        self,
        hidden_dim: int,
        feed_forward_length: int,
        clamp_threshold: float,
        quant_config: QuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.feed_forward_length = feed_forward_length
        self.clamp_threshold = clamp_threshold
        self.quantized = quant_config is not None
        linear_cls = QuantizedLinear if quant_config is not None else Linear
        kwargs = (
            {"quant_config": quant_config} if quant_config is not None else {}
        )
        self.gate_proj = linear_cls(
            hidden_dim, feed_forward_length, bias=False, **kwargs
        )
        self.up_proj = linear_cls(
            hidden_dim, feed_forward_length, bias=False, **kwargs
        )
        self.down_proj = linear_cls(
            feed_forward_length, hidden_dim, bias=False, **kwargs
        )
        self.fuse_gate_up = bool(
            quant_config is not None and quant_config.can_use_fused_mlp
        )

    def forward(self, x: Tensor) -> Tensor:
        """Applies the gated activation and the down projection."""
        if self.fuse_gate_up:
            gate_up = quant_ops.matmul(
                x,
                quant_ops.concat_weights(
                    self.gate_proj.weight, self.up_proj.weight, axis=0
                ),
            )
            gate, up = gate_up.split(
                [self.feed_forward_length, self.feed_forward_length], axis=-1
            )
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        if self.clamp_threshold:
            gate = gate.clip(max=self.clamp_threshold)
            up = up.clip(min=-self.clamp_threshold, max=self.clamp_threshold)
        if self.quantized:
            # Ripple's kernels compute SwiGLU in FP32 before BF16 requantization.
            output_dtype = gate.dtype
            gate_fp32 = gate.cast(DType.float32)
            up_fp32 = up.cast(DType.float32)
            activation = (gate_fp32 * F.sigmoid(gate_fp32) * up_fp32).cast(
                output_dtype
            )
            return self.down_proj(activation)
        return self.down_proj(gate * F.sigmoid(gate) * up)
