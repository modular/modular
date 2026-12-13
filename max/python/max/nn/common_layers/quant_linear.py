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

"""Quantize-aware Linear / MLP layers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from max.driver import Device
from max.nn import Module
from max.nn.common_layers.activation import (
    activation_function_from_name,
)
from max.nn.common_layers.linear import (
    QKVLinear,
    col_parallel,
    row_parallel,
)
from max.nn.module import _TransparentKey
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded
from typing_extensions import Self

from . import quant_ops
from ._layer_distribution import is_hidden_state_mapping_compatible
from .mesh_axis import TP
from .quant_tensor import QTensor, QuantAwareTensor, weight_mapping


class QuantizedLinear(Module[[Tensor], Tensor]):
    """Quantize-aware linear transformation ``x @ weight.T + bias``."""

    weight: QuantAwareTensor
    bias: Tensor | Literal[0]
    """Bias :obj:`~max.tensor.Tensor`, or ``0`` when disabled."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        bias: bool = True,
        quant_config: QuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = quant_ops.quantized_weight(out_dim, in_dim, quant_config)
        self.bias = Tensor.zeros((out_dim,)) if bias else 0

    def __tree_flatten__(self) -> tuple[dict[Any, Any], None]:
        """Returns the children, with no path segment for a quantized weight.

        A :class:`~.quant_tensor.QTensor` already names its fields as the
        checkpoint names this projection's tensors, ``weight`` beside
        ``weight_scale`` and so on, so it adds no segment of its own.
        """
        children, meta = super().__tree_flatten__()
        return {
            _TransparentKey(key)
            if key == "weight" and isinstance(value, QTensor)
            else key: value
            for key, value in children.items()
        }, meta

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Self:
        """Moves the weight and any tensor bias to ``target`` in place."""
        self.weight = self.weight.to(target)
        if isinstance(self.bias, QuantAwareTensor):
            self.bias = self.bias.to(target)
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Applies the quantize-aware projection ``x @ weight.T + bias``."""
        return quant_ops.matmul(x, self.weight) + self.bias


class QuantizedMLP(Module[[Tensor], Tensor]):
    """Quantize-aware gated MLP.

    Computes ``down_proj(activation(gate_proj(x)) * up_proj(x))``. Gate and
    up are one matmul via ``quant_ops.concat_weights``. When constructed
    with ``quant_config``, all three projections share it. The quantize
    entrypoint also substitutes this class for a common MLP when gate and
    up are fake-quantized, leaving ``down_proj`` as it was.
    """

    gate_proj: QuantizedLinear
    up_proj: QuantizedLinear
    down_proj: QuantizedLinear

    def __init__(
        self,
        hidden_dim: int,
        feed_forward_length: int,
        bias: bool = False,
        activation_function: str | Callable[[Tensor], Tensor] = "silu",
        *,
        quant_config: QuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feed_forward_length = feed_forward_length
        self.gate_proj = QuantizedLinear(
            in_dim=hidden_dim,
            out_dim=feed_forward_length,
            bias=bias,
            quant_config=quant_config,
        )
        self.up_proj = QuantizedLinear(
            in_dim=hidden_dim,
            out_dim=feed_forward_length,
            bias=bias,
            quant_config=quant_config,
        )
        self.down_proj = QuantizedLinear(
            in_dim=feed_forward_length,
            out_dim=hidden_dim,
            bias=bias,
            quant_config=quant_config,
        )
        self.activation_function = (
            activation_function_from_name(activation_function)
            if isinstance(activation_function, str)
            else activation_function
        )

    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        """Requires replicated tokens wherever the gate projection splits features."""
        weight = weight_mapping(self.gate_proj.weight)
        split_axes = [
            axis
            for axis, placement in zip(
                weight.mesh.axis_names, weight.placements, strict=True
            )
            if isinstance(placement, Sharded)
        ]
        return is_hidden_state_mapping_compatible(
            mapping, weight.mesh, replicated_axes=split_axes
        )

    def distribute(self, *, mesh: DeviceMesh, tp_axis: str = TP) -> Self:
        """Splits the intermediate features over the selected mesh axis."""
        col_parallel(self.gate_proj, tp_axis, mesh=mesh)  # type: ignore[type-var]
        col_parallel(self.up_proj, tp_axis, mesh=mesh)  # type: ignore[type-var]
        row_parallel(self.down_proj, tp_axis, mesh=mesh)  # type: ignore[type-var]
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Applies the gated MLP to ``x``."""
        # Fuse the gate and up projections into a single matmul.
        gate_up_weight = quant_ops.concat_weights(
            self.gate_proj.weight, self.up_proj.weight, axis=0
        )
        gate_up = quant_ops.matmul(x, gate_up_weight)
        gate, up = gate_up.split(
            [self.feed_forward_length, self.feed_forward_length], axis=-1
        )
        # Without a bias, skip the adds of zero rather than stage them.
        if isinstance(self.gate_proj.bias, Tensor):
            gate = gate + self.gate_proj.bias
        if isinstance(self.up_proj.bias, Tensor):
            up = up + self.up_proj.bias
        return self.down_proj(self.activation_function(gate) * up)


class QuantizedQKVLinear(QKVLinear):
    """Unstacked q/k/v projection that fuses through ``concat_weights``.

    Substituted for :class:`QKVLinear` before compile when q, k, and v are
    all targeted. A stacked checkpoint is one weight already, so it keeps
    :class:`QKVLinear`. ``concat_weights`` dispatches on the weight type.
    """

    @property
    def fused_weight(self) -> Tensor:
        """Returns the stacked weight.

        Unstacked rows fuse in :meth:`forward`. ``clip_qkv`` reads this
        property and cannot clamp packed quantized weights.
        """
        if self._stacked:
            return self.weight
        raise TypeError(
            "q, k, and v fuse in QuantizedQKVLinear.forward via concat_weights"
        )

    def forward(self, x: Tensor) -> Tensor:
        """Applies one matmul over the fused q||k||v weight."""
        if self._stacked:
            return super().forward(x)
        return (
            quant_ops.matmul(
                x,
                quant_ops.concat_weights(
                    self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                ),
            )
            + self.fused_bias
        )


def tensor_parallel_mlp(
    layer: QuantizedMLP, tp_axis: str | None = None
) -> QuantizedMLP:
    """Parallelizes the quantized MLP across the tensor dimension.

    Args:
        layer: The MLP to split.
        tp_axis: The mesh axis to split over. Defaults to the ``tp`` axis.

    Returns:
        ``layer``, with its feed-forward axis split over ``tp_axis``.
    """
    return layer.distribute(
        mesh=layer.gate_proj.weight.mesh, tp_axis=tp_axis or TP
    )
