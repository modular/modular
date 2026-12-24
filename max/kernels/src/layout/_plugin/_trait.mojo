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
"""Defines the compile-time hooks a backend implements to customize `layout`.
"""

from std._plugin.selector import Plugin
from std.collections.string.string_span import _get_kgen_string
from std.memory import AddressSpace
from std.sys import align_of

from max.gpu import block_idx
from max.gpu.host import Dim, GridBlockLaunchConfig

from ..coord import Coord, Idx, coord
from ..layout import TensorLayout, row_major
from ..owned_tensor import OwnedGPUEngine, OwnedTensorEngine
from ..tensor_engine import DefaultEngine, TensorEngine
from ..tile_tensor import TileTensor
from ..tile_io import (
    GenericToLocalTileCopier,
    LocalToGenericTileCopier,
    TileCopier,
)


trait LayoutPluginHooks(Plugin):
    """Defines compile-time hooks for target-specific `layout` behavior."""

    comptime name: __mlir_type.`!kgen.string`
    """The stable plugin identifier used by the target selector."""

    comptime TensorEngineFor[
        L: TensorLayout, A: AddressSpace
    ]: TensorEngine = DefaultEngine[element_width=1]
    """The `TensorEngine` backing a tile of layout `L` in address space `A`.

    Some targets want one engine for every space; others need a different one
    per space -- an accelerator whose global memory is a memref but whose
    scratch is an ordinary pointer, say. A backend whose handle bakes in the
    tile's static extents reads them from `L`.
    """

    # TODO(GPUA-172): Delete once a backend's plugin defines what the built-in
    # address space names mean on it.
    comptime global_address_space: AddressSpace = AddressSpace.generic
    """The address space a kernel sees device global memory in."""

    comptime OwnedEngineFor[
        LayoutType: TensorLayout, address_space: AddressSpace
    ]: OwnedTensorEngine = OwnedGPUEngine[]
    """The `OwnedTensorEngine` that allocates a tile of layout `LayoutType` that
    a kernel owns, in address space `address_space`."""

    @staticmethod
    def tile_shape[
        OutLayout: TensorLayout, elem_bytes: Int
    ]() -> Tuple[Int, Int]:
        """The `(rows, cols)` of one tile, for an output of layout `OutLayout`
        whose widest tile element has `elem_bytes` bytes. The tile must divide
        the output's extents.

        For a rank-1 output of `N` elements, `foreach_fusion_tile` also asks
        for the tile of the column `[N, 1]` and uses only its `rows`. It reads
        the output as `[rows, N / rows]`, so `rows` must divide `N`."""
        return (16, 16)

    @staticmethod
    def launch_config[
        tile_shape: Tuple[Int, Int]
    ](num_tiles_m: Int, num_tiles_n: Int) -> GridBlockLaunchConfig:
        """The launch of a tile loop's kernel. By default, one block for each
        tile and one thread for each element of the tile. This needs the
        default `stage_shape` of `(1, 1)`."""
        comptime stage = Self.stage_shape[tile_shape]
        comptime assert (
            stage[0] == 1 and stage[1] == 1
        ), "a plugin that changes `stage_shape` must override `launch_config`"
        return GridBlockLaunchConfig(
            grid_dim=Dim(num_tiles_n, num_tiles_m),
            block_dim=Dim(tile_shape[0] * tile_shape[1]),
        )

    @staticmethod
    @always_inline
    def iterate_tiles[
        OutLayout: TensorLayout, tile_shape: Tuple[Int, Int]
    ](func: Some[def(Coord[...])]):
        """Calls `func` once for each output tile that this block computes,
        with the tile's coordinate in tiles. By default, one tile, at the
        block's index."""
        func(Coord(block_idx.y, block_idx.x))

    comptime stage_shape[tile_shape: Tuple[Int, Int]]: Tuple[Int, Int] = (1, 1)
    """The shape of the part of a `tile_shape` tile that one thread stages.

    By default, each thread of a block stages one element of the tile, so the
    shape is `(1, 1)`.
    """

    comptime LoadCopier[
        tile_shape: Tuple[Int, Int]
    ]: TileCopier & Defaultable & Deinitable = GenericToLocalTileCopier[
        row_major(Idx[tile_shape[0]], Idx[tile_shape[1]])
    ]
    """Stages a tile: copies it from device global memory into a stage tile."""

    comptime StoreCopier[
        tile_shape: Tuple[Int, Int]
    ]: TileCopier & Defaultable & Deinitable = LocalToGenericTileCopier[
        row_major(Idx[tile_shape[0]], Idx[tile_shape[1]])
    ]
    """Copies a stage tile back to its tile in device global memory."""

    comptime MaskDType[dtype: DType]: DType = DType.bool
    """The dtype of a tile that holds a mask of a `dtype` tile.

    A mask element is 1 where its condition holds and 0 where it does not. By
    default a mask is a `bool` tile. A target whose tiles cannot hold `bool`
    gives another dtype, such as `dtype` itself.
    """

    @staticmethod
    @always_inline
    def fill_mask[
        src_mut: Bool,
        LayoutType: TensorLayout,
        dst_origin: MutOrigin,
        src_origin: Origin[mut=src_mut],
        address_space: AddressSpace,
        Engine: TensorEngine,
        //,
        dtype: DType,
    ](
        dst: TileTensor[
            dtype=Self.MaskDType[dtype],
            LayoutType=LayoutType,
            origin=dst_origin,
            address_space=address_space,
            Engine=Engine,
        ],
        src: TileTensor[
            mut=src_mut,
            dtype=dtype,
            LayoutType=LayoutType,
            origin=src_origin,
            address_space=address_space,
            Engine=Engine,
        ],
    ):
        """Fills `dst` with the mask of `src`: 1 where an element of `src` is
        not zero, and 0 where it is zero.

        The default writes a `bool` mask, so a plugin that changes `MaskDType`
        must also override this."""
        comptime assert (
            Self.MaskDType[dtype] == DType.bool
        ), "a plugin that changes `MaskDType` must override `fill_mask`"
        comptime assert (
            LayoutType.shape_known
        ), "`fill_mask` requires a statically known layout"
        comptime for element in range(LayoutType.static_product):
            var value = src.load[alignment=align_of[dtype]()](coord[element])
            dst.store[alignment=align_of[Self.MaskDType[dtype]]()](
                coord[element],
                value.ne(type_of(value)(0)).cast[Self.MaskDType[dtype]](),
            )


struct DefaultLayoutPlugin(LayoutPluginHooks):
    """Provides the default `layout` behavior."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["default"]()
