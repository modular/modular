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

"""Quantized tensor wrappers."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any, ClassVar, TypeAlias, TypeGuard

from max import functional as F
from max.driver import CPU, Device
from max.dtype import DType
from max.graph import DimLike, Shape
from max.nn import Module
from max.nn._weight_utils import new_parameter
from max.nn.kernels import (
    mxfp4_dequant,
    mxfp8_dequant,
    nvfp4_dequant,
    quantize_block_scaled_with_amax,
    quantize_dynamic_block_scaled,
    quantize_dynamic_block_scaled_mxfp4,
)
from max.nn.module import _TransparentKey, module_dataclass
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Sharded,
)
from typing_extensions import Self

MAX_E2M1 = 6.0
MAX_E4M3 = 448.0


def _ceildiv(n: int, d: int) -> int:
    return (n + d - 1) // d


class QTensor(Module[[], None]):
    """Base class for quantized tensor wrappers.

    QTensors are :class:`~max.nn.Module` subclasses so that
    parameter discovery finds the inner tensors. They are data wrappers, not
    callable layers — pass them to a quantized kernel op
    (such as ``quant_ops.matmul``).
    """

    def forward(self) -> None:
        """Raises, since a QTensor is a data wrapper rather than a layer."""
        raise NotImplementedError("QTensor is not a callable layer")

    @property
    def local_shards(self) -> tuple[Self, ...]:
        """Per-device shards of this tensor; subclasses implement it."""
        raise NotImplementedError("QTensor does not support local_shards")

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh the tensor is placed on; subclasses implement it."""
        raise NotImplementedError("mesh is not implemented for QTensor")

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Self:
        """Returns a copy placed on ``target``; subclasses implement it."""
        raise NotImplementedError("to() is not implemented for QTensor")


# --------------------------------------------------------------------------- #
# Weight containers
#
# Each holds a checkpoint's pre-quantized weight, with every companion tensor
# it needs listed as its own field, so the layout of a format reads off its
# class.
# --------------------------------------------------------------------------- #


class _QuantizedWeight(QTensor):
    """A quantized weight whose fields carry the checkpoint's names.

    A checkpoint stores a quantized projection's packed data as its
    ``weight``, beside the scales, and the fields follow suit. Held as
    ``proj``, the weight loads ``proj.weight`` and ``proj.weight_scale``;
    held by a :class:`~.quant_linear.QuantizedLinear`, which adds no path
    segment for it, it loads the same names.
    """

    weight: Tensor


class FP8BlockTensor(_QuantizedWeight):
    """FP8 block-scaled quantized tensor.

    Args:
        weight: Packed ``float8_e4m3fn`` data of shape ``[rows, cols]``.
        weight_scale_inv: Per-block inverse ``float32`` scales of shape
            ``[ceil(rows / block_m), ceil(cols / block_k)]``.
        block_size: Per-block size as ``(block_m, block_k)``.
    """

    weight_scale_inv: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale_inv: Tensor,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale_inv = weight_scale_inv
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, int],
        *,
        block_size: tuple[int, int] = (128, 128),
    ) -> FP8BlockTensor:
        """Builds a :class:`FP8BlockTensor` of the given shape, with all zeros."""
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        return cls(
            weight=new_parameter((rows, cols), dtype=DType.float8_e4m3fn),
            weight_scale_inv=new_parameter(
                (_ceildiv(rows, block_m), _ceildiv(cols, block_k)),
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
    ) -> FP8BlockTensor:
        """Builds a zero-filled stack of ``num_experts`` weights of ``shape``.

        ``weight`` and ``weight_scale_inv`` gain a leading expert axis on
        ``device``. ``scale_dtype`` is the dtype the scales are stored in, which
        a checkpoint may pick differently from the ``float32`` the kernels read;
        :meth:`with_scale_dtype` casts them.
        """
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        return cls(
            weight=new_parameter(
                (num_experts, rows, cols),
                dtype=DType.float8_e4m3fn,
                device=device,
            ),
            weight_scale_inv=new_parameter(
                (
                    num_experts,
                    _ceildiv(rows, block_m),
                    _ceildiv(cols, block_k),
                ),
                dtype=scale_dtype,
                device=device,
            ),
            block_size=block_size,
        )

    def with_scale_dtype(self, dtype: DType) -> FP8BlockTensor:
        """Returns this tensor with its scales cast to ``dtype``.

        Returns ``self`` when the scales already have ``dtype``.
        """
        if self.weight_scale_inv.dtype == dtype:
            return self
        return FP8BlockTensor(
            weight=self.weight,
            weight_scale_inv=self.weight_scale_inv.cast(dtype),
            block_size=self.block_size,
        )

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    @property
    def unpacked_shape(self) -> Shape:
        """The logical ``[rows, cols]``, which ``weight`` holds one per byte."""
        return self.weight.shape

    def dequantize(self, dtype: DType = DType.bfloat16) -> Tensor:
        """Decodes the weight: ``weight * weight_scale_inv``, block by block.

        Each ``block_size`` block of ``weight`` is multiplied by its entry of
        ``weight_scale_inv``. The product is taken in float32 and rounded once
        to ``dtype``, so the result is exact in bfloat16 only when each scaled
        value fits bfloat16's mantissa, as it does for power-of-two scales.

        Args:
            dtype: The dtype of the result.

        Returns:
            The decoded weight, ``[rows, cols]`` in ``dtype``.

        Raises:
            ValueError: If the weight is not rank 2, its dimensions are not
                multiples of the block, or the scales are not one entry per
                block. Ragged edge blocks are not supported.
        """
        rows, cols = self._check_tiles()
        block_m, block_k = self.block_size
        values = self.weight.cast(DType.float32).reshape(
            [rows // block_m, block_m, cols // block_k, block_k]
        )
        scales = self.weight_scale_inv.cast(DType.float32).reshape(
            [rows // block_m, 1, cols // block_k, 1]
        )
        return (values * scales).reshape([rows, cols]).cast(dtype)

    def _check_tiles(self) -> tuple[int, int]:
        """Returns ``(rows, cols)`` if the weight and scales tile exactly."""
        weight_dims = tuple(int(d) for d in self.weight.shape)
        scale_dims = tuple(int(d) for d in self.weight_scale_inv.shape)
        if len(weight_dims) != 2:
            raise ValueError(
                "a block-scaled FP8 weight must be rank 2, got shape "
                f"{weight_dims}"
            )
        block_m, block_k = self.block_size
        rows, cols = weight_dims
        if rows % block_m or cols % block_k:
            raise ValueError(
                "FP8 block dequantization needs both dimensions to be "
                f"multiples of the block {self.block_size}, got {weight_dims}"
            )
        expected = (rows // block_m, cols // block_k)
        if scale_dims != expected:
            raise ValueError(
                f"the block scales of a {weight_dims} FP8 weight with block "
                f"{self.block_size} must have shape {expected}, got "
                f"{scale_dims}"
            )
        return rows, cols

    def shard(self, axis: int, mesh: DeviceMesh) -> FP8BlockTensor:
        """Co-shard both leaves along ``axis`` onto ``mesh``.

        Args:
            axis: Tensor axis to shard along (same index into both
                ``weight.shape`` and ``weight_scale_inv.shape``).
            mesh: 1-D :class:`DeviceMesh` to scatter onto.

        Returns:
            A new :class:`FP8BlockTensor` whose ``weight`` and
            ``weight_scale_inv`` leaves are each distributed
            ``Sharded(axis=axis)`` across ``mesh``.
        """
        mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
        return FP8BlockTensor(
            weight=self.weight.to(mapping),
            weight_scale_inv=self.weight_scale_inv.to(mapping),
            block_size=self.block_size,
        )

    @property
    def local_shards(self) -> tuple[FP8BlockTensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            FP8BlockTensor(
                weight=self.weight.local_shards[i],
                weight_scale_inv=self.weight_scale_inv.local_shards[i],
                block_size=self.block_size,
            )
            for i in range(self.weight.num_shards)
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the packed ``weight`` tensor."""
        return self.weight.mesh

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale_inv._mapping = mapping

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> FP8BlockTensor:
        """Returns a copy with ``weight`` and its scales placed on ``target``."""
        return FP8BlockTensor(
            weight=self.weight.to(target),
            weight_scale_inv=self.weight_scale_inv.to(target),
            block_size=self.block_size,
        )


class NVFP4Tensor(_QuantizedWeight):
    """NVFP4 (modelopt) block-scaled quantized tensor.

    NVFP4 packs two ``float4_e2m1fn`` values per ``uint8`` and applies two
    scale levels: a per-16-element block scale (``float8_e4m3fn``) and a
    per-tensor global scale (``weight_scale_2``, ``float32``). The activation
    scale (``input_scale``, ``float32``) is *static* — loaded from the
    checkpoint — and used to normalize activations before dynamic block
    quantization (see :func:`~.quant_ops._matmul_nvfp4`).

    Args:
        weight: Packed ``uint8`` weight data of shape ``[rows, cols // 2]``.
        weight_scale: Per-block ``float8_e4m3fn`` scales of shape
            ``[ceil(rows / block_m), ceil(cols / block_k)]``.
        weight_scale_2: Per-tensor ``float32`` global scale, scalar ``()``
            (or ``[num_experts]`` when stacked for grouped MoE).
        input_scale: Static per-tensor ``float32`` activation scale, scalar
            ``()`` (or ``[num_experts]`` when stacked).
        block_size: Per-block size as ``(block_m, block_k)``; ``(1, 16)`` for
            NVFP4.
    """

    weight_scale: Tensor
    weight_scale_2: Tensor
    input_scale: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale: Tensor,
        weight_scale_2: Tensor,
        input_scale: Tensor,
        block_size: tuple[int, int] = (1, 16),
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale
        self.weight_scale_2 = weight_scale_2
        self.input_scale = input_scale
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, int],
        *,
        block_size: tuple[int, int] = (1, 16),
    ) -> NVFP4Tensor:
        """Builds a zero-filled :class:`NVFP4Tensor` of logical ``shape``.

        ``shape`` is the *unpacked* Linear-convention ``[out_dim, in_dim]``.
        The packed ``weight`` leaf has half the trailing dimension.
        """
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        return cls(
            weight=new_parameter((rows, cols // 2), dtype=DType.uint8),
            weight_scale=new_parameter(
                (_ceildiv(rows, block_m), _ceildiv(cols, block_k)),
                dtype=DType.float8_e4m3fn,
            ),
            weight_scale_2=new_parameter((), dtype=DType.float32, device=CPU()),
            input_scale=new_parameter((), dtype=DType.float32, device=CPU()),
            block_size=block_size,
        )

    @classmethod
    def stacked_zeros(
        cls,
        num_experts: int,
        shape: tuple[int, int],
        *,
        scales_per_expert: int = 1,
        block_size: tuple[int, int] = (1, 16),
        device: DeviceMapping | None = None,
    ) -> NVFP4Tensor:
        """Builds a zero-filled stack of ``num_experts`` weights of ``shape``.

        ``weight`` and ``weight_scale`` gain a leading expert axis on
        ``device``. The per-tensor scales stay on the host as
        ``[num_experts]``, or ``[num_experts, scales_per_expert]`` for a fused
        weight that keeps each part's scale.
        """
        rows, cols = int(shape[0]), int(shape[1])
        block_m, block_k = block_size
        scalars = (
            (num_experts, scales_per_expert)
            if scales_per_expert > 1
            else (num_experts,)
        )
        return cls(
            weight=new_parameter(
                (num_experts, rows, cols // 2), dtype=DType.uint8, device=device
            ),
            weight_scale=new_parameter(
                (
                    num_experts,
                    _ceildiv(rows, block_m),
                    _ceildiv(cols, block_k),
                ),
                dtype=DType.float8_e4m3fn,
                device=device,
            ),
            weight_scale_2=new_parameter(
                scalars, dtype=DType.float32, device=CPU()
            ),
            input_scale=new_parameter(
                scalars, dtype=DType.float32, device=CPU()
            ),
            block_size=block_size,
        )

    def local_experts(self, device: int) -> NVFP4Tensor:
        """``device``'s experts of a stack sharded on its expert axis.

        Unlike :attr:`local_shards`, the per-expert host scales are cut to the
        same experts.
        """
        weight = self.weight.local_shards[device]
        n = int(weight.shape[0])
        rows = slice(device * n, (device + 1) * n)
        return NVFP4Tensor(
            weight=weight,
            weight_scale=self.weight_scale.local_shards[device],
            weight_scale_2=self.weight_scale_2[rows],
            input_scale=self.input_scale[rows],
            block_size=self.block_size,
        )

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    @property
    def unpacked_shape(self) -> Shape:
        """The logical ``[rows, cols]``: ``weight`` packs two values a byte."""
        rows, packed_cols = self.weight.shape
        return Shape([rows, packed_cols * 2])

    def dequantize(self, dtype: DType = DType.bfloat16) -> Tensor:
        """Decodes the weight: each E2M1 value times its block and tensor scale.

        Args:
            dtype: The dtype of the result, ``bfloat16`` or ``float32``.

        Returns:
            The decoded weight, :attr:`unpacked_shape` in ``dtype``.
        """
        return nvfp4_dequant(
            self.weight, self.weight_scale, self.weight_scale_2, out_type=dtype
        )

    def shard(self, axis: int, mesh: DeviceMesh) -> NVFP4Tensor:
        """Co-shard ``weight``/``weight_scale`` along ``axis`` onto ``mesh``."""
        mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
        return NVFP4Tensor(
            weight=self.weight.to(mapping),
            weight_scale=self.weight_scale.to(mapping),
            weight_scale_2=self.weight_scale_2,
            input_scale=self.input_scale,
            block_size=self.block_size,
        )

    @property
    def local_shards(self) -> tuple[NVFP4Tensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        n = self.weight.num_shards
        return tuple(
            NVFP4Tensor(
                weight=self.weight.local_shards[i],
                weight_scale=self.weight_scale.local_shards[i],
                weight_scale_2=self.weight_scale_2,
                input_scale=self.input_scale,
                block_size=self.block_size,
            )
            for i in range(n)
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the packed ``weight`` tensor."""
        return self.weight.mesh

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale._mapping = mapping

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> NVFP4Tensor:
        """Returns a copy with ``weight`` and ``weight_scale`` on ``target``."""
        return NVFP4Tensor(
            weight=self.weight.to(target),
            weight_scale=self.weight_scale.to(target),
            # weight_scale_2 and input_scale stay on CPU
            weight_scale_2=self.weight_scale_2,
            input_scale=self.input_scale,
            block_size=self.block_size,
        )


class CompressedTensorsNVFP4Tensor(_QuantizedWeight):
    """NVFP4 as compressed-tensors stores it.

    The packed ``weight`` and block ``weight_scale`` are an
    :class:`NVFP4Tensor`'s. The per-tensor ``weight_global_scale`` and
    ``input_global_scale`` are the reciprocals of its ``weight_scale_2`` and
    ``input_scale``. :func:`~.quant_ops.stack` and :func:`~.quant_ops.matmul`
    read it as an :class:`NVFP4Tensor` and invert the global scales in the
    graph, once per stack.

    Args:
        weight: Packed ``uint8`` weight data of shape ``[rows, cols // 2]``.
        weight_scale: Per-block ``float8_e4m3fn`` scales of shape
            ``[ceil(rows / block_m), ceil(cols / block_k)]``.
        weight_global_scale: Per-tensor ``float32`` global scale, scalar
            ``()``.
        input_global_scale: Static per-tensor ``float32`` activation global
            scale, scalar ``()``.
        block_size: Per-block size as ``(block_m, block_k)``; ``(1, 16)`` for
            NVFP4.
    """

    weight_scale: Tensor
    weight_global_scale: Tensor
    input_global_scale: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale: Tensor,
        weight_global_scale: Tensor,
        input_global_scale: Tensor,
        block_size: tuple[int, int] = (1, 16),
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale
        self.weight_global_scale = weight_global_scale
        self.input_global_scale = input_global_scale
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, int],
        *,
        block_size: tuple[int, int] = (1, 16),
    ) -> CompressedTensorsNVFP4Tensor:
        """Builds a zero weight of logical ``shape``.

        As :meth:`NVFP4Tensor.zeros`, but with global scales of one: the
        reciprocal of a zero scale would dequantize the zero weight to NaN.
        """
        zeros = NVFP4Tensor.zeros(shape, block_size=block_size)
        return cls(
            weight=zeros.weight,
            weight_scale=zeros.weight_scale,
            weight_global_scale=Tensor.ones(
                (), dtype=DType.float32, device=CPU()
            ),
            input_global_scale=Tensor.ones(
                (), dtype=DType.float32, device=CPU()
            ),
            block_size=block_size,
        )

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    def as_nvfp4(self) -> NVFP4Tensor:
        """This weight with modelopt's per-tensor scales.

        Inverts each global scale; stack the weights first to invert a
        stack once.
        """
        return NVFP4Tensor(
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_scale_2=1.0 / self.weight_global_scale,
            input_scale=1.0 / self.input_global_scale,
            block_size=self.block_size,
        )

    def _with_data(
        self, weight: Tensor, weight_scale: Tensor
    ) -> CompressedTensorsNVFP4Tensor:
        """Returns a copy holding ``weight`` and ``weight_scale``."""
        return CompressedTensorsNVFP4Tensor(
            weight=weight,
            weight_scale=weight_scale,
            weight_global_scale=self.weight_global_scale,
            input_global_scale=self.input_global_scale,
            block_size=self.block_size,
        )

    def shard(
        self, axis: int, mesh: DeviceMesh
    ) -> CompressedTensorsNVFP4Tensor:
        """Co-shard ``weight``/``weight_scale`` along ``axis`` onto ``mesh``."""
        mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
        return self._with_data(
            self.weight.to(mapping), self.weight_scale.to(mapping)
        )

    @property
    def local_shards(self) -> tuple[CompressedTensorsNVFP4Tensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            self._with_data(w, s)
            for w, s in zip(
                self.weight.local_shards,
                self.weight_scale.local_shards,
                strict=True,
            )
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the packed ``weight`` tensor."""
        return self.weight.mesh

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale._mapping = mapping

    def to(
        self, target: Device | DeviceMesh | DeviceMapping
    ) -> CompressedTensorsNVFP4Tensor:
        """Returns a copy with ``weight`` and ``weight_scale`` on ``target``.

        The global scales stay on the host.
        """
        return self._with_data(
            self.weight.to(target), self.weight_scale.to(target)
        )


class MXFP8Tensor(_QuantizedWeight):
    """MXFP8 (OCP microscaling) block-scaled quantized tensor.

    One unpacked ``float8_e4m3fn`` value per byte, with one power-of-two
    ``float8_e8m0fnu`` scale per 32-element block along K. MX is pure block
    scaling: unlike :class:`NVFP4Tensor` there is no per-tensor second level
    and no static activation scale.

    Args:
        weight: ``float8_e4m3fn`` weight data of shape ``[.., rows, cols]``.
        weight_scale: Per-block ``float8_e8m0fnu`` scales of shape
            ``[.., ceil(rows / block_m), ceil(cols / block_k)]``, in
            checkpoint order; the matmuls interleave them for the kernel
            (see :func:`~.quant_ops.matmul`).
        block_size: Per-block size as ``(block_m, block_k)``; ``(1, 32)`` for
            MXFP8.
    """

    #: Dtype of the stored ``weight``.
    storage_dtype: ClassVar[DType] = DType.float8_e4m3fn
    #: Logical values held per stored ``weight`` element.
    values_per_byte: ClassVar[int] = 1
    #: Dtype of ``weight_scale``.
    scale_dtype: ClassVar[DType] = DType.float8_e8m0fnu

    weight_scale: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale: Tensor,
        block_size: tuple[int, int] = (1, 32),
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, ...],
        *,
        block_size: tuple[int, int] = (1, 32),
    ) -> MXFP8Tensor:
        """Builds a zero-filled :class:`MXFP8Tensor` of shape ``[.., rows, cols]``.

        Leading dimensions (such as stacked experts) are kept on both leaves.
        """
        *lead, rows, cols = (int(d) for d in shape)
        block_m, block_k = block_size
        return cls(
            weight=new_parameter(
                (*lead, rows, cols // cls.values_per_byte),
                dtype=cls.storage_dtype,
            ),
            weight_scale=new_parameter(
                (*lead, _ceildiv(rows, block_m), _ceildiv(cols, block_k)),
                dtype=cls.scale_dtype,
            ),
            block_size=block_size,
        )

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    def shard(self, axis: int, mesh: DeviceMesh) -> MXFP8Tensor:
        """Co-shard ``weight``/``weight_scale`` along ``axis`` onto ``mesh``."""
        mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
        return MXFP8Tensor(
            weight=self.weight.to(mapping),
            weight_scale=self.weight_scale.to(mapping),
            block_size=self.block_size,
        )

    @property
    def local_shards(self) -> tuple[MXFP8Tensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            MXFP8Tensor(
                weight=self.weight.local_shards[i],
                weight_scale=self.weight_scale.local_shards[i],
                block_size=self.block_size,
            )
            for i in range(self.weight.num_shards)
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the ``weight`` tensor."""
        return self.weight.mesh

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale._mapping = mapping

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> MXFP8Tensor:
        """Returns a copy with ``weight`` and ``weight_scale`` on ``target``."""
        return MXFP8Tensor(
            weight=self.weight.to(target),
            weight_scale=self.weight_scale.to(target),
            block_size=self.block_size,
        )


class MXFP4Tensor(_QuantizedWeight):
    """MXFP4 (OCP microscaling) block-scaled quantized tensor.

    Two ``e2m1`` codes packed per ``uint8``, with one power-of-two
    ``float8_e8m0fnu`` scale per 32-element block along K. Same two leaves
    as :class:`MXFP8Tensor`; only the stored dtype and packing differ.

    Args:
        weight: Packed ``uint8`` weight data of shape ``[.., rows, cols // 2]``.
        weight_scale: Per-block ``float8_e8m0fnu`` scales of shape
            ``[.., ceil(rows / block_m), ceil(cols / block_k)]``. The AMD
            matmul consumes this rank-2 layout directly.
        block_size: Per-block size as ``(block_m, block_k)``; ``(1, 32)`` for
            MXFP4.
    """

    #: Dtype of the stored ``weight``.
    storage_dtype: ClassVar[DType] = DType.uint8
    #: Logical values held per stored ``weight`` element.
    values_per_byte: ClassVar[int] = 2
    #: Dtype of ``weight_scale``.
    scale_dtype: ClassVar[DType] = DType.float8_e8m0fnu

    weight_scale: Tensor

    def __init__(
        self,
        *,
        weight: Tensor,
        weight_scale: Tensor,
        block_size: tuple[int, int] = (1, 32),
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale
        self._block_size = block_size

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, ...],
        *,
        block_size: tuple[int, int] = (1, 32),
    ) -> MXFP4Tensor:
        """Builds a zero-filled :class:`MXFP4Tensor` of logical ``[.., rows, cols]``.

        ``shape`` is *unpacked*; the packed ``weight`` leaf has half the
        trailing dimension. Leading dimensions are kept on both leaves.
        """
        *lead, rows, cols = (int(d) for d in shape)
        block_m, block_k = block_size
        return cls(
            weight=new_parameter(
                (*lead, rows, cols // cls.values_per_byte),
                dtype=cls.storage_dtype,
            ),
            weight_scale=new_parameter(
                (*lead, _ceildiv(rows, block_m), _ceildiv(cols, block_k)),
                dtype=cls.scale_dtype,
            ),
            block_size=block_size,
        )

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    def shard(self, axis: int, mesh: DeviceMesh) -> MXFP4Tensor:
        """Co-shard ``weight``/``weight_scale`` along ``axis`` onto ``mesh``."""
        mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
        return MXFP4Tensor(
            weight=self.weight.to(mapping),
            weight_scale=self.weight_scale.to(mapping),
            block_size=self.block_size,
        )

    @property
    def local_shards(self) -> tuple[MXFP4Tensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            MXFP4Tensor(
                weight=self.weight.local_shards[i],
                weight_scale=self.weight_scale.local_shards[i],
                block_size=self.block_size,
            )
            for i in range(self.weight.num_shards)
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the packed ``weight`` tensor."""
        return self.weight.mesh

    @property
    def _mapping(self) -> DeviceMapping:
        return self.weight.mapping

    @_mapping.setter
    def _mapping(self, mapping: DeviceMapping) -> None:
        self.weight._mapping = mapping
        self.weight_scale._mapping = mapping

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> MXFP4Tensor:
        """Returns a copy with ``weight`` and ``weight_scale`` on ``target``."""
        return MXFP4Tensor(
            weight=self.weight.to(target),
            weight_scale=self.weight_scale.to(target),
            block_size=self.block_size,
        )


class Int8Tensor(_QuantizedWeight):
    """Symmetric int8 weight with one float32 scale per output row (W8A8).

    ``weight`` holds ``round(w / weight_scale)`` in ``[-127, 127]`` and
    ``weight_scale`` each row's ``absmax / 127``, with no zero point. The
    matmul quantizes the activation per token itself, so there is no
    activation scale. A row's scale covers all of its input features, so
    the weight splits by its rows, never by its input features.

    Args:
        weight: ``int8`` weight data of shape ``[rows, cols]``.
        weight_scale: ``float32`` scales of shape ``[rows, 1]``.
    """

    #: Dtype of the stored ``weight``.
    storage_dtype: ClassVar[DType] = DType.int8
    #: Dtype of ``weight_scale``.
    scale_dtype: ClassVar[DType] = DType.float32

    weight_scale: Tensor

    def __init__(self, *, weight: Tensor, weight_scale: Tensor) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale

    @property
    def block_size(self) -> tuple[int, int]:
        """One scale per row: a block is one row by every input feature."""
        return (1, int(self.weight.shape[-1]))

    @property
    def local_shards(self) -> tuple[Int8Tensor, ...]:
        """Per-device shards, pairing each ``weight`` shard with its scales."""
        return tuple(
            Int8Tensor(weight=weight, weight_scale=scale)
            for weight, scale in zip(
                self.weight.local_shards,
                self.weight_scale.local_shards,
                strict=True,
            )
        )

    @property
    def mesh(self) -> DeviceMesh:
        """Device mesh of the ``weight`` tensor."""
        return self.weight.mesh

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Int8Tensor:
        """Returns a copy with ``weight`` and ``weight_scale`` on ``target``."""
        return Int8Tensor(
            weight=self.weight.to(target),
            weight_scale=self.weight_scale.to(target),
        )


# --------------------------------------------------------------------------- #
# Activation containers
# --------------------------------------------------------------------------- #


@module_dataclass(frozen=True)
class NVFP4Activation(QTensor):
    """NVFP4-quantized activation tensor.

    Args:
        data: Packed ``uint8`` FP4 tokens of shape ``[total_tokens, K / 2]``.
        scales: Block scales in the padded SF-atom layout.
        input_scale: The ``float32`` scale these tokens were quantized with.
        scales_offset: Per-expert offset into the padded ``scales``.
    """

    data: Tensor
    scales: Tensor
    input_scale: Tensor
    scales_offset: Tensor


@module_dataclass(frozen=True)
class MXFP8Activation(QTensor):
    """MXFP8-quantized activation tensor, rows sorted by expert.

    Args:
        data: ``float8_e4m3fn`` tokens of shape ``[total_tokens, K]``.
        scales: ``float8_e8m0fnu`` block scales, one per 32 values, in the
            padded SF-atom layout.
        scales_offset: Per-expert offset into the padded ``scales``.
    """

    data: Tensor
    scales: Tensor
    scales_offset: Tensor


@module_dataclass(frozen=True)
class FP8BlockActivation(QTensor):
    """FP8 block-quantized activation tensor.

    Args:
        data: ``float8_e4m3fn`` tokens of shape ``[total_tokens, K]``.
        scales: ``float32`` scales, one per ``(1, block_k)`` block.
    """

    data: Tensor
    scales: Tensor


# --------------------------------------------------------------------------- #
# On-the-fly quantizers
#
# Each holds a native-precision weight and is also its format's container,
# reading the container's fields from the quantization it builds on first use.
# They are written against ``Tensor`` and the ``F.functional`` kernel
# wrappers, so they trace the same way eagerly and under ``F.lazy()`` with no
# ``TensorValue`` round trip.
# --------------------------------------------------------------------------- #


def _scales_as_rows(scales: Tensor, rows: int, k_blocks: int) -> Tensor:
    """Returns block scales in the rank-2 ``[rows, K // block]`` layout.

    The block-scaled quantize kernel hands back the rank-5 SF-atom layout on
    NVIDIA SM100/SM120 and rank-2 elsewhere. Containers hold rank-2 -- the
    layout a checkpoint stores -- so dispatch sees one shape whatever
    produced the weight, and the matmul re-interleaves where it needs to.

    The rank-5 layout ``[ceil(rows / 128), ceil(k_blocks / 4), 32, 4, 4]``
    pads rows to 128 and scale columns to 4, so the flattened tensor is
    sliced back to the logical extent rather than reshaped onto it.
    """
    if len(scales.shape) == 2:
        return scales
    m_tiles, k_tiles = int(scales.shape[0]), int(scales.shape[1])
    padded = scales.permute([0, 3, 2, 1, 4]).reshape(
        [m_tiles * 128, k_tiles * 4]
    )
    return padded[:rows, :k_blocks]


def _error_stats(source: Tensor, restored: Tensor) -> Tensor:
    """Returns ``[sum_sq_error, sum_sq_source, max_abs_error]`` (float32, [3]).

    ``restored`` is the float32 dequantization of the *same* quantized values
    the matmul consumes, so the numbers describe the served weight.
    """
    original = source.cast(DType.float32)
    error = restored - original
    return F.concat(
        [
            (error * error).sum(axis=None),
            (original * original).sum(axis=None),
            F.abs(error).max(axis=None),
        ],
        axis=0,
    )


# The pre-quantized weights a quantizer can wrap: each decodes itself to
# bfloat16, which the quantizer then quantizes to its own format.
_PREQUANTIZED_SOURCES = (FP8BlockTensor, NVFP4Tensor)


def values_shape(weight: Tensor | FP8BlockTensor | NVFP4Tensor) -> Shape:
    """Returns the ``[rows, cols]`` of a quantizer's source values.

    A pre-quantized source reports its unpacked shape, since NVFP4 packs two
    values in each byte of its ``weight``.

    Args:
        weight: A native-precision weight, or a pre-quantized
            :class:`FP8BlockTensor` or :class:`NVFP4Tensor`.

    Returns:
        The shape of the values ``weight`` holds, one element per value.
    """
    if isinstance(weight, _PREQUANTIZED_SOURCES):
        return weight.unpacked_shape
    return weight.shape


class _Quantizer(QTensor):
    """Wraps a native-precision weight, quantizing it on first use.

    Unlike the containers above, which hold a checkpoint's pre-quantized
    weight and scales, this holds the checkpoint's native-precision
    ``weight``, as ``_tensor``. A subclass also derives from its format's
    container and exposes the container's fields as read-only properties,
    so quant ops dispatch on it as on the container. The properties read
    :attr:`quant_tensor`, which quantizes on first use and caches the
    container, so repeated matmuls -- eager or traced -- quantize once. A
    subclass wanting to re-quantize under different parameters invalidates
    ``quant_tensor`` instead.

    ``_tensor`` is the only state: the scales are derived from it. Placement
    therefore moves ``_tensor`` and drops any cached quantization, which is
    rebuilt on the new placement at next use (see :meth:`to`).

    Everything here is format-independent; a subclass supplies only
    ``_quantize`` and its container's fields.

    The wrapped weight may itself be pre-quantized: an
    :class:`FP8BlockTensor`, as a block-scaled FP8 checkpoint holds it, or an
    :class:`NVFP4Tensor`, as an NVFP4 checkpoint holds it. Then
    :attr:`_source_values` is its ``dequantize``, the bfloat16 tensor every
    format quantizes and every error is measured against. Otherwise
    ``_tensor`` already is the values. A wrapped container keeps the
    checkpoint's names: its ``weight`` and scales load as this quantizer's
    own.
    """

    _tensor: Tensor | FP8BlockTensor | NVFP4Tensor
    _block_size: tuple[int, int]
    _report_error: bool = False
    _mse_sweep_scales: bool = False

    def __init__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int],
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ):
        if report_error and type(self)._dequantize is _Quantizer._dequantize:
            # Fail at construction, not deep inside tracing.
            raise NotImplementedError(
                f"{type(self).__name__} cannot report its quantization error"
            )
        shape = values_shape(tensor)
        if int(shape[-1]) % block_size[-1]:
            raise ValueError(
                f"{type(self).__name__} needs a K that is a multiple of "
                f"{block_size[-1]}, got {shape[-1]}"
            )
        if isinstance(tensor, FP8BlockTensor):
            # Fail here, not when the first decode is traced.
            tensor._check_tiles()
        self._tensor = tensor
        self._block_size = block_size
        self._report_error = report_error
        self._mse_sweep_scales = mse_sweep_scales

    def _quantize(self) -> QTensor:
        """Produces the quantized container. The only format-specific part."""
        raise NotImplementedError

    def _dequantize(self, quantized: QTensor) -> Tensor:
        """Returns ``quantized`` decoded to float32, to measure its error.

        Format-specific, like :meth:`_quantize`. A format that cannot decode
        in the graph does not override it and cannot report its error.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot report its quantization error"
        )

    @property
    def reports_error(self) -> bool:
        """Whether quantizing also prints this weight's quantization error."""
        return self._report_error

    def _print_error(self, quantized: QTensor) -> None:
        """Measures and prints the error of ``quantized``, if reporting.

        Called from :meth:`quant_tensor` with the container it built. Adds
        ops beside the quantization that consume the same quantized values,
        and prints
        ``[sum_sq_error, sum_sq_source, max_abs_error]`` under
        ``quant_error.<weight name>``. Does nothing unless the quantizer was
        built with ``report_error=True``.

        Raises:
            ValueError: If reporting and the wrapped tensor is not a named
                weight, which is the case outside ``compile``.
        """
        if not self._report_error:
            return
        name = self._weight.external_name
        if name is None:
            raise ValueError(
                "cannot report quantization error for a tensor that is not a "
                "named weight; compile names weights after their path"
            )
        stats = _error_stats(self._source_values, self._dequantize(quantized))
        F.print(stats.to(CPU()), f"quant_error.{name}")

    @property
    def _weight(self) -> Tensor:
        """The wrapped weight's own tensor: the packed data, or ``_tensor``."""
        if isinstance(self._tensor, _PREQUANTIZED_SOURCES):
            return self._tensor.weight
        return self._tensor

    @cached_property
    def _source_values(self) -> Tensor:
        """The weight as bfloat16 values: decoded, or ``_tensor``."""
        if isinstance(self._tensor, _PREQUANTIZED_SOURCES):
            return self._tensor.dequantize(DType.bfloat16)
        return self._tensor

    def _mse_scales_sweep(self) -> QTensor:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement MSE scales sweep."
        )

    @cached_property
    def quant_tensor(self) -> Any:
        """The quantization of the wrapped tensor, built on first use.

        Prints the quantization error when this quantizer was built with
        ``report_error=True``.
        """
        if self._mse_sweep_scales:
            result = self._mse_scales_sweep()
        else:
            result = self._quantize()
        self._print_error(result)
        return result

    @property
    def shape(self) -> Shape:
        """The shape of the weight's values, unpacked if it is packed."""
        return values_shape(self._tensor)

    @property
    def block_size(self) -> tuple[int, int]:
        """Quantization block shape as ``(rows, cols)``."""
        return self._block_size

    def _scale_grid(self) -> tuple[int, int]:
        """The ``(rows, K // block)`` extent of the rank-2 block scales."""
        return (
            int(self.shape[0]),
            int(self.shape[1]) // self.block_size[1],
        )

    def __tree_flatten__(self) -> tuple[dict[str, Any], None]:
        # Not vars(self): that also holds the cached quant_tensor once it is
        # computed, which is no weight to load. The tensor is keyed by its
        # checkpoint name, though the attribute `weight` is the packed field.
        # ``_report_error`` and ``_mse_sweep_scales`` ride along so a
        # rebuilt copy, which skips ``__init__``, keeps both.
        children: dict[Any, Any] = {
            "_block_size": self._block_size,
            "_report_error": self._report_error,
            "_mse_sweep_scales": self._mse_sweep_scales,
        }
        if isinstance(self._tensor, Module):
            # A wrapped FP8 container loads its two tensors under the
            # checkpoint's own names, so it adds no path segment.
            children[_TransparentKey("_tensor")] = self._tensor
        else:
            children["weight"] = self._tensor
        return children, None

    def __tree_setattr__(self, key: Any, value: Any) -> None:
        super().__tree_setattr__("_tensor" if key == "weight" else key, value)

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Self:
        """Places the wrapped tensor on ``target``, in place.

        In place because :meth:`~max.nn.Module.to` discards a
        child's return value. The cached quantization, if any, was built on
        the old placement, so it is dropped rather than moved: its scales are
        a function of the wrapped tensor and are rebuilt where it now lives.
        """
        self._tensor = self._tensor.to(target)
        self.__dict__.pop("_source_values", None)
        self.__dict__.pop("quant_tensor", None)
        return self


class NVFP4TensorQuantizer(_Quantizer, NVFP4Tensor):
    """On-the-fly NVFP4 quantization of a bf16 weight.

    A fused group (gate||up, q||k||v) pins one global amax, the max across
    its members, via :meth:`pin_global_amax` before the packed leaves are
    read. :func:`~.quant_ops.concat_nvfp4` does that so every member's block
    scales match the single ``weight_scale_2`` concat keeps.
    """

    _pinned_amax: Tensor | None = None

    def __init__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int] = (1, 16),
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ):
        super().__init__(
            tensor,
            block_size,
            report_error=report_error,
            mse_sweep_scales=mse_sweep_scales,
        )

    def _reduction_amax(self) -> Tensor:
        """Returns this tensor's abs-max as a CPU float32 scalar."""
        return (
            F.abs(self._source_values)
            .max(axis=None)
            .reshape([])
            .cast(DType.float32)
            .to(CPU())
        )

    def pin_global_amax(self, amax: Tensor) -> None:
        """Quantizes with ``amax`` instead of this tensor's own maximum.

        ``concat_nvfp4`` pins the same value on every fake-quant member of a
        fused group before reading their packed leaves. The pin has to land
        before the first quantization; a later pin cannot change block scales
        that were already encoded with a different global scale.

        Args:
            amax: Shared abs-max, a CPU float32 scalar.

        Raises:
            RuntimeError: If this tensor was already quantized without a pin.
        """
        if "quant_tensor" in self.__dict__:
            if self._pinned_amax is None:
                raise RuntimeError(
                    "NVFP4TensorQuantizer was quantized before its fused "
                    "global scale was pinned"
                )
            return
        self._pinned_amax = amax

    def _quantize(self, block_amax: Tensor | None = None) -> NVFP4Tensor:
        # ``block_amax`` replaces each block's own abs-max (a multiplier from
        # the MSE search); values past it saturate.
        # A fused group shares one global scale. Block scales encoded with a
        # member's own amax would not match the weight_scale_2 concat keeps.
        amax = (
            self._pinned_amax
            if self._pinned_amax is not None
            else self._reduction_amax()
        )
        encode_scale = (MAX_E2M1 * MAX_E4M3) / amax
        decode_scale = 1.0 / encode_scale

        source = self._source_values
        if block_amax is None:
            packed, scales = quantize_dynamic_block_scaled(
                source,
                tensor_sf=encode_scale,
                sf_vector_size=self.block_size[1],
                scales_type=DType.float8_e4m3fn,
                out_type=DType.uint8,
            )
        else:
            packed, scales = quantize_block_scaled_with_amax(
                source,
                block_amax,
                tensor_sf=encode_scale,
                sf_vector_size=self.block_size[1],
            )
        input_scale = self.input_scale

        result = NVFP4Tensor(
            weight=packed,
            weight_scale=_scales_as_rows(scales, *self._scale_grid()),
            weight_scale_2=decode_scale,
            input_scale=input_scale,
        )
        return result

    def _dequantize(self, quantized: QTensor) -> Tensor:
        assert isinstance(quantized, NVFP4Tensor)
        return nvfp4_dequant(
            quantized.weight,
            quantized.weight_scale,
            quantized.weight_scale_2,
            out_type=DType.float32,
        )

    def _mse_scales_sweep(
        self,
        mse_start: float = 0.25,
        mse_end: float = 4.0,
        mse_step: float = 0.1,
    ) -> NVFP4Tensor:
        # One candidate per iteration, so the graph holds a single float32
        # reconstruction instead of one per multiplier.
        import math

        source = self._source_values
        dims = source.shape
        block_shape: list[DimLike] = [
            *dims[:-1],
            dims[-1] // self._block_size[1],
            self._block_size[1],
        ]
        # A view of the bf16 weight. Casting it to float32 would keep a
        # second full copy live for every matrix in the export graph.
        block_weight = source.reshape(block_shape)
        block_amax = F.max(F.abs(block_weight), axis=-1).cast(DType.float32)
        scale_shape = block_shape[:-1]
        # Exact float32 multipliers. F.arange would take the device's bf16
        # default, and a 0.25 step of 0.1 never lands on 1.0, the block's
        # own abs-max. Without that candidate a block can lose to plain
        # quantization.
        num_candidates = math.ceil(round((mse_end - mse_start) / mse_step, 6))
        mults = [mse_start + i * mse_step for i in range(num_candidates)]
        if mse_start <= 1.0 < mse_end and not any(
            abs(mult - 1.0) < 1e-6 for mult in mults
        ):
            mults.append(1.0)
        candidates = F.constant(mults, DType.float32, source.device)
        # ``input_scale`` is cached on first read. Read it here, because the
        # first read inside ``step`` would cache a value from the loop body
        # that the quantization after the loop then returns.
        _ = self.input_scale
        # One global scale for every candidate. A fused group already pinned
        # its shared amax; otherwise pin this tensor's own for the search.
        pinned = self._pinned_amax
        if pinned is None:
            self._pinned_amax = self._reduction_amax()
        try:
            index = F.constant(0, DType.int64, CPU())
            limit = F.constant(len(mults), DType.int64, CPU())
            best_error = F.full_like(block_amax, float("inf"))
            best_mult = F.full_like(block_amax, 0)
            scale_ones = [1] * int(block_amax.rank)

            def step(
                index: Tensor, best_error: Tensor, best_mult: Tensor
            ) -> tuple[Tensor, Tensor, Tensor]:
                picked = F.gather(
                    candidates,
                    index.to(candidates.device).reshape([1]),
                    axis=0,
                )
                candidate = (
                    picked.reshape(scale_ones)
                    .broadcast_to(best_mult.shape)
                    .cast(best_mult.dtype)
                )
                quantized = self._quantize(
                    (block_amax * candidate).reshape(scale_shape)
                )
                restored = self._dequantize(quantized).reshape(block_shape)
                error = F.sum((block_weight - restored) ** 2, axis=-1)
                better = error < best_error
                return (
                    index + 1,
                    F.where(better, error, best_error),
                    F.where(better, candidate, best_mult),
                )

            _index, _best_error, best_mult = F.while_loop(
                (index, best_error, best_mult),
                lambda index, _best_error, _best_mult: index < limit,
                step,
            )
            return self._quantize((block_amax * best_mult).reshape(scale_shape))
        finally:
            self._pinned_amax = pinned

    # The base class stores these as attributes. These stay read-only views
    # of the cached quantized tensor so dispatch can read them the same way.
    @property
    def weight(self) -> Tensor:  # type: ignore[override]
        """Packed NVFP4 weights."""
        return self.quant_tensor.weight

    @property
    def weight_scale(self) -> Tensor:  # type: ignore[override]
        """FP8 block scales."""
        return self.quant_tensor.weight_scale

    @property
    def weight_scale_2(self) -> Tensor:  # type: ignore[override]
        """Global weight scaling factor."""
        return self.quant_tensor.weight_scale_2

    @cached_property
    def input_scale(self) -> Tensor:  # type: ignore[override]
        """Global activations scaling factor, always 1.0 for a quantizer.

        Built here instead of read from :attr:`quant_tensor`. Reading the
        cached container quantizes the weight, and a fused group must pin its
        shared amax before any member does. Callers that need only this
        scale, such as the expert-parallel dispatch, would otherwise
        quantize a gate projection before its up projection is joined to it.
        Cached, so every read returns the same tensor.
        """
        return Tensor.ones((), dtype=DType.float32, device=CPU())


class MXFP8Quantizer(_Quantizer, MXFP8Tensor):
    """On-the-fly MXFP8 quantization of a bf16 weight.

    MXFP8 is pure block scaling, so unlike :class:`NVFP4TensorQuantizer`
    there is no amax pass and no per-tensor scale: ``tensor_sf`` stays at its
    identity default.
    """

    def __init__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int] = (1, 32),
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ):
        super().__init__(
            tensor,
            block_size,
            report_error=report_error,
            mse_sweep_scales=mse_sweep_scales,
        )

    def _quantize(self) -> MXFP8Tensor:
        data, scales = quantize_dynamic_block_scaled(
            self._source_values,
            sf_vector_size=self.block_size[1],
            scales_type=MXFP8Tensor.scale_dtype,
            out_type=MXFP8Tensor.storage_dtype,
        )
        return MXFP8Tensor(
            weight=data,
            weight_scale=_scales_as_rows(scales, *self._scale_grid()),
            block_size=self.block_size,
        )

    def _dequantize(self, quantized: QTensor) -> Tensor:
        assert isinstance(quantized, MXFP8Tensor)
        return mxfp8_dequant(
            quantized.weight, quantized.weight_scale, out_type=DType.float32
        )

    @cached_property
    def quant_tensor(self) -> MXFP8Tensor:
        """The MXFP8 quantization of the wrapped tensor, built on first use."""
        result = self._quantize()
        self._print_error(result)
        return result

    # Read-only views of the cached quantized tensor, as for NVFP4.
    @property
    def weight(self) -> Tensor:  # type: ignore[override]
        """Quantized ``float8_e4m3fn`` weights."""
        return self.quant_tensor.weight

    @property
    def weight_scale(self) -> Tensor:  # type: ignore[override]
        """E8M0 block scales."""
        return self.quant_tensor.weight_scale


class MXFP4Quantizer(_Quantizer, MXFP4Tensor):
    """On-the-fly MXFP4 quantization of a bf16 weight.

    Uses the dedicated MXFP4 op rather than the shared block-scaled one. It
    returns rank-2 ``[N, K // 32]`` scales on every target, which is both the
    layout the container holds and the layout the AMD matmul consumes.
    """

    def __init__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int] = (1, 32),
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ):
        super().__init__(
            tensor,
            block_size,
            report_error=report_error,
            mse_sweep_scales=mse_sweep_scales,
        )

    def _quantize(self) -> MXFP4Tensor:
        data, scales = quantize_dynamic_block_scaled_mxfp4(
            self._source_values,
            scales_type=MXFP4Tensor.scale_dtype,
            out_type=MXFP4Tensor.storage_dtype,
        )
        return MXFP4Tensor(
            weight=data, weight_scale=scales, block_size=self.block_size
        )

    def _dequantize(self, quantized: QTensor) -> Tensor:
        assert isinstance(quantized, MXFP4Tensor)
        return mxfp4_dequant(
            quantized.weight, quantized.weight_scale, out_type=DType.float32
        )

    @cached_property
    def quant_tensor(self) -> MXFP4Tensor:
        """The MXFP4 quantization of the wrapped tensor, built on first use."""
        result = self._quantize()
        self._print_error(result)
        return result

    # Read-only views of the cached quantized tensor, as for NVFP4.
    @property
    def weight(self) -> Tensor:  # type: ignore[override]
        """Packed MXFP4 weights, two ``e2m1`` codes per byte."""
        return self.quant_tensor.weight

    @property
    def weight_scale(self) -> Tensor:  # type: ignore[override]
        """E8M0 block scales."""
        return self.quant_tensor.weight_scale


# --------------------------------------------------------------------------- #
# Type aliases and guards
# --------------------------------------------------------------------------- #


class Int8Quantizer(_Quantizer, Int8Tensor):
    """On-the-fly int8 W8A8 quantization of a bf16 weight.

    The weight may also arrive pre-quantized, as an :class:`FP8BlockTensor`
    or an :class:`NVFP4Tensor`: it is decoded to bfloat16 and then rounded to
    int8.

    Rounds each row to the nearest multiple of its ``absmax / 127``. An
    all-zero row keeps a scale of 1, so its weights stay zero. The result is
    an :class:`Int8Tensor`, built on first use and cached.

    Args:
        tensor: The weight to quantize, of shape ``[rows, cols]``.
        block_size: The block one scale covers. Defaults to one row by every
            input feature, the only layout the int8 matmul reads.
        report_error: Whether to print the quantization error when the
            weight is quantized.
        mse_sweep_scales: Accepted for the common quantizer signature; int8
            quantization ignores it.
    """

    def __init__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int] | None = None,
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ):
        super().__init__(
            tensor,
            block_size or (1, int(values_shape(tensor)[-1])),
            report_error=report_error,
            mse_sweep_scales=mse_sweep_scales,
        )

    def _quantize(self) -> Int8Tensor:
        values = self._source_values.cast(DType.float32)
        absmax = F.max(F.abs(values), axis=-1)
        scale = F.where(absmax > 0.0, absmax / 127.0, 1.0)
        weight = F.clamp(F.round(values / scale), -127.0, 127.0)
        return Int8Tensor(weight=weight.cast(DType.int8), weight_scale=scale)

    def _dequantize(self, quantized: QTensor) -> Tensor:
        assert isinstance(quantized, Int8Tensor)
        return quantized.weight.cast(DType.float32) * quantized.weight_scale

    @cached_property
    def quant_tensor(self) -> Int8Tensor:
        """The int8 quantization of the wrapped tensor, built on first use."""
        result = self._quantize()
        self._print_error(result)
        return result

    @property
    def block_size(self) -> tuple[int, int]:
        """One scale per row: a block is one row by every input feature."""
        return self._block_size

    # Read-only views of the cached quantized tensor, as for NVFP4.
    @property
    def weight(self) -> Tensor:  # type: ignore[override]
        """Quantized ``int8`` weights."""
        return self.quant_tensor.weight

    @property
    def weight_scale(self) -> Tensor:  # type: ignore[override]
        """Per-row ``float32`` scales."""
        return self.quant_tensor.weight_scale


QuantAwareTensor: TypeAlias = (
    Tensor
    | FP8BlockTensor
    | NVFP4Tensor
    | CompressedTensorsNVFP4Tensor
    | MXFP8Tensor
    | MXFP4Tensor
    | Int8Tensor
    | NVFP4TensorQuantizer
    | MXFP8Quantizer
    | MXFP4Quantizer
    | Int8Quantizer
    | NVFP4Activation
    | MXFP8Activation
    | FP8BlockActivation
)
"""A weight that a quantized layer accepts.

It is a plain :class:`~max.tensor.Tensor` or one of the quantized tensor,
quantizer, or activation wrappers in this module.
"""


def weight_mapping(weight: QuantAwareTensor) -> DeviceMapping:
    """Reads the underlying tensor layout without materializing quantized data."""
    if isinstance(weight, _Quantizer):
        return weight._weight.mapping
    if isinstance(weight, _QuantizedWeight):
        return weight.weight.mapping
    if isinstance(weight, Tensor):
        return weight.mapping
    return weight.data.mapping


def all_fp8_block(
    weights: Sequence[QuantAwareTensor],
) -> TypeGuard[Sequence[FP8BlockTensor]]:
    """Narrow a sequence of mixed weights to a homogeneous FP8 sequence."""
    return all(isinstance(w, FP8BlockTensor) for w in weights)


def all_nvfp4(
    weights: Sequence[QuantAwareTensor],
) -> TypeGuard[Sequence[NVFP4Tensor]]:
    """Narrow a sequence of mixed weights to a homogeneous NVFP4 sequence."""
    return all(isinstance(w, NVFP4Tensor) for w in weights)


def all_compressed_tensors_nvfp4(
    weights: Sequence[QuantAwareTensor],
) -> TypeGuard[Sequence[CompressedTensorsNVFP4Tensor]]:
    """Narrow a sequence of mixed weights to compressed-tensors NVFP4."""
    return all(isinstance(w, CompressedTensorsNVFP4Tensor) for w in weights)


def all_mxfp8(
    weights: Sequence[QuantAwareTensor],
) -> TypeGuard[Sequence[MXFP8Tensor]]:
    """Narrow a sequence of mixed weights to a homogeneous MXFP8 sequence."""
    return all(isinstance(w, MXFP8Tensor) for w in weights)


def all_mxfp4(
    weights: Sequence[QuantAwareTensor],
) -> TypeGuard[Sequence[MXFP4Tensor]]:
    """Narrow a sequence of mixed weights to a homogeneous MXFP4 sequence."""
    return all(isinstance(w, MXFP4Tensor) for w in weights)


__all__ = [
    "FP8BlockActivation",
    "FP8BlockTensor",
    "Int8Quantizer",
    "Int8Tensor",
    "MXFP4Quantizer",
    "MXFP4Tensor",
    "MXFP8Activation",
    "MXFP8Quantizer",
    "MXFP8Tensor",
    "NVFP4Activation",
    "NVFP4Tensor",
    "NVFP4TensorQuantizer",
    "QTensor",
    "QuantAwareTensor",
    "all_fp8_block",
    "all_mxfp4",
    "all_mxfp8",
    "all_nvfp4",
    "values_shape",
]
