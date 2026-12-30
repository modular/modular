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
"""FP8 block-scaled weights as ModelOpt's ``FP8_PB_WO`` export stores them.

ModelOpt stores each 128x128 tile's scale as ``weight_scale``, a ``float32``
``[rows / 128, 1, cols / 128, 1]`` tensor: the 2-D block grid
:class:`~max.nn.common_layers.quant_tensor.FP8BlockTensor` reads, with two unit
axes. The weight declares the scale under the checkpoint's own name and shape,
and the graph drops the unit axes, so every engine loads the stored bytes with
no rename and no host copy. The squeeze depends only on the weight, so the
graph compiler hoists it into ``$init``.
"""

from __future__ import annotations

from max.driver import Device
from max.dtype import DType
from max.nn._weight_utils import new_parameter
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.common_layers.quant_tensor import FP8BlockTensor, QTensor
from max.nn.legacy.quant_config import QuantConfig
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded

__all__ = ["ModelOptFP8BlockTensor", "checkpoint_linear"]


def _scale_axis(axis: int, rank: int) -> int:
    """Returns the stored scale's axis for ``axis`` of a rank-``rank`` weight.

    The stored scale has a unit axis after the row blocks and one after the
    column blocks, so only the weight's last axis moves.
    """
    axis %= rank
    return axis + 1 if axis == rank - 1 else axis


def _scale_mapping(mapping: DeviceMapping, rank: int) -> DeviceMapping:
    """Returns the stored scale's placement for a weight's ``mapping``."""
    return DeviceMapping(
        mapping.mesh,
        tuple(
            Sharded(_scale_axis(placement.axis, rank))
            if isinstance(placement, Sharded)
            else placement
            for placement in mapping.placements
        ),
    )


class ModelOptFP8BlockTensor(FP8BlockTensor):
    """An FP8 block-scaled weight whose scales keep ModelOpt's 4-D layout.

    Args:
        weight: Packed ``float8_e4m3fn`` data of shape ``[rows, cols]``, or
            ``[experts, rows, cols]`` for a stack.
        weight_scale: Per-block scales of shape
            ``[ceil(rows / block_m), 1, ceil(cols / block_k), 1]``, behind the
            same leading expert axis as ``weight``.
        block_size: Per-block size as ``(block_m, block_k)``.
    """

    weight_scale: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale: Tensor,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        # The base's constructor stores a 2-D ``weight_scale_inv``, which this
        # weight derives from the stored scale instead.
        QTensor.__init__(self)
        self.weight = weight
        self.weight_scale = weight_scale
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, int],
        *,
        block_size: tuple[int, int] = (128, 128),
    ) -> ModelOptFP8BlockTensor:
        """Builds a weight of ``shape`` with all zeros."""
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        return cls(
            weight=new_parameter((rows, cols), dtype=DType.float8_e4m3fn),
            weight_scale=new_parameter(
                (-(-rows // block_m), 1, -(-cols // block_k), 1),
                dtype=DType.float32,
            ),
            block_size=block_size,
        )

    @classmethod
    def stacked_zeros(
        cls,
        num_experts: int,
        shape: tuple[int, int],
        *,
        block_size: tuple[int, int] = (128, 128),
        scale_dtype: DType = DType.float32,
        device: DeviceMapping | None = None,
    ) -> ModelOptFP8BlockTensor:
        """Builds a zero-filled stack of ``num_experts`` weights of ``shape``.

        The weight and its stored scales gain a leading expert axis on
        ``device``, and the scales are stored in ``scale_dtype``.
        """
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        return cls(
            weight=new_parameter(
                (num_experts, rows, cols),
                dtype=DType.float8_e4m3fn,
                device=device,
            ),
            weight_scale=new_parameter(
                (num_experts, -(-rows // block_m), 1, -(-cols // block_k), 1),
                dtype=scale_dtype,
                device=(
                    None if device is None else _scale_mapping(device, rank=3)
                ),
            ),
            block_size=block_size,
        )

    def with_scale_dtype(self, dtype: DType) -> ModelOptFP8BlockTensor:
        """Returns this weight with its stored scales cast to ``dtype``.

        Returns ``self`` when the scales already have ``dtype``.
        """
        if self.weight_scale.dtype == dtype:
            return self
        return ModelOptFP8BlockTensor(
            weight=self.weight,
            weight_scale=self.weight_scale.cast(dtype),
            block_size=self.block_size,
        )

    @property
    def weight_scale_inv(self) -> Tensor:
        """The block grid the FP8 kernels read, ``[rows / bm, cols / bk]``.

        A stack keeps its leading expert axis.
        """
        rank = self.weight_scale.rank
        return self.weight_scale.squeeze(rank - 1).squeeze(rank - 3)

    @weight_scale_inv.setter
    def weight_scale_inv(self, value: Tensor) -> None:
        raise AttributeError(
            "a ModelOpt FP8 weight derives its block grid from weight_scale"
        )

    def shard(self, axis: int, mesh: DeviceMesh) -> ModelOptFP8BlockTensor:
        """Co-shards the weight and its scales along the weight's ``axis``."""
        return self.to(DeviceMapping(mesh, (Sharded(axis=axis),)))

    @property
    def local_shards(self) -> tuple[ModelOptFP8BlockTensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            ModelOptFP8BlockTensor(
                weight=weight,
                weight_scale=scale,
                block_size=self.block_size,
            )
            for weight, scale in zip(
                self.weight.local_shards,
                self.weight_scale.local_shards,
                strict=True,
            )
        )

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale._mapping = _scale_mapping(mapping, self.weight.rank)

    def to(
        self, target: Device | DeviceMesh | DeviceMapping
    ) -> ModelOptFP8BlockTensor:
        """Returns a copy with the weight and its scales placed on ``target``.

        A mapping that splits the weight's rows or columns splits the scales'
        row or column blocks.
        """
        scale_target = (
            _scale_mapping(target, self.weight.rank)
            if isinstance(target, DeviceMapping)
            else target
        )
        return ModelOptFP8BlockTensor(
            weight=self.weight.to(target),
            weight_scale=self.weight_scale.to(scale_target),
            block_size=self.block_size,
        )


def checkpoint_linear(
    in_dim: int, out_dim: int, quant_config: QuantConfig | None
) -> QuantizedLinear:
    """Returns a bias-free projection that loads the checkpoint as stored.

    An FP8 block-scaled projection takes ModelOpt's 4-D scales; any other
    projection is a plain :class:`QuantizedLinear`.

    Args:
        in_dim: The input width.
        out_dim: The output width.
        quant_config: The site's quantization, or ``None`` for BF16.
    """
    linear = QuantizedLinear(
        in_dim=in_dim, out_dim=out_dim, bias=False, quant_config=quant_config
    )
    if isinstance(linear.weight, FP8BlockTensor):
        linear.weight = ModelOptFP8BlockTensor.zeros(
            (out_dim, in_dim), block_size=linear.weight.block_size
        )
    return linear
