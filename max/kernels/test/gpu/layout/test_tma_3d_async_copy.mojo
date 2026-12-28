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

from std.sys import align_of, size_of

from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu import block_idx, grid_dim, thread_idx
from layout import Coord, TileTensor, coord, row_major
from layout.layout import Layout
from layout.tile_tensor import stack_allocation
from layout._fillers import arange
from layout._host_device_tile_tensor import HostDeviceTileTensor
from layout.swizzle import make_swizzle
from layout.tma_async import (
    SharedMemBarrier,
    TMATensorTile,
    _idx_product,
    create_tensor_tile,
)
from std.memory import unsafe_stack_allocation
from std.testing import assert_equal


# Test loading a single 3d tile.
@__llvm_arg_metadata(tma_tile, `nvvm.grid_constant`)
def test_tma_3d_load_kernel[
    dtype: DType,
    dst_layout: Layout,
    cta_tile_shape: Coord,
    desc_shape: Coord,
    smem_layout: Layout,
    dst_origin: MutOrigin,
](
    dst: TileTensor[
        dtype,
        type_of(
            row_major[dst_layout.static_shape[0], dst_layout.static_shape[1]]()
        ),
        dst_origin,
    ],
    tma_tile: TMATensorTile[dtype, cta_tile_shape, desc_shape],
):
    comptime assert (
        _idx_product[cta_tile_shape]() == smem_layout.size()
    ), "CTA Tile and SMEM tile should be the same size"

    comptime dst_dim0 = dst_layout.static_shape[0]
    comptime dst_dim1 = dst_layout.static_shape[1]

    comptime cta_tile_dim0 = Int(cta_tile_shape[0])
    comptime cta_tile_dim1 = Int(cta_tile_shape[1])
    comptime cta_tile_dim2 = Int(cta_tile_shape[2])

    comptime assert (
        dst_dim1 == cta_tile_dim2
    ), "dst and cta should have the same last dimension for these test cases"

    var smem_tile = stack_allocation[
        dtype=dtype, address_space=.shared, alignment=128
    ](
        row_major[
            smem_layout.static_shape[0],
            smem_layout.static_shape[1],
            smem_layout.static_shape[2],
        ]()
    )

    comptime expected_bytes = _idx_product[cta_tile_shape]() * size_of[dtype]()

    var mbar = unsafe_stack_allocation[
        1,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()

    if thread_idx.x == 0:
        mbar[].init()
        mbar[].expect_bytes(Int32(expected_bytes))
        tma_tile.async_copy_3d(
            smem_tile,
            mbar[],
            (
                block_idx.x * cta_tile_dim2,
                block_idx.y * cta_tile_dim1,
                block_idx.z * cta_tile_dim0,
            ),
        )
    # Ensure all threads see initialized mbarrier
    barrier()
    mbar[].wait()

    var idx = (
        block_idx.z * grid_dim.y + block_idx.y
    ) * grid_dim.x + block_idx.x
    for i in range(cta_tile_dim0):
        var smem_tile_i = smem_tile.tile[1, cta_tile_dim1, cta_tile_dim2](
            Coord(i, 0, 0)
        )

        var dst_tile = dst.tile[cta_tile_dim1, cta_tile_dim2](
            Coord(idx * cta_tile_dim0 + i, 0)
        )
        if thread_idx.x == 0:
            dst_tile.copy_from(smem_tile_i)


def test_tma_3d_load_row_major[
    dtype: DType,
    src_layout: Layout,
    cta_tile_layout: Layout,
    smem_tile_layout: Layout,
    swizzle_mode: TensorMapSwizzle,
](ctx: DeviceContext) raises:
    print("test_tma_3d_load")

    comptime src_dim0 = src_layout.static_shape[0]
    comptime src_dim1 = src_layout.static_shape[1]
    comptime src_dim2 = src_layout.static_shape[2]

    comptime cta_tile_dim0 = cta_tile_layout.static_shape[0]
    comptime cta_tile_dim1 = cta_tile_layout.static_shape[1]
    comptime cta_tile_dim2 = cta_tile_layout.static_shape[2]

    comptime dst_layout = row_major[
        src_dim0 * src_dim1 * src_dim2 // cta_tile_dim2, cta_tile_dim2
    ]()

    var src = HostDeviceTileTensor[dtype](
        row_major[src_dim0, src_dim1, src_dim2](), ctx
    )
    var dst = HostDeviceTileTensor[dtype](
        row_major[dst_layout.static_shape[0], dst_layout.static_shape[1]](),
        ctx,
    )

    arange(src.host_tensor(), 1)
    src.to_device()

    var tma_tensor = create_tensor_tile[
        coord[cta_tile_dim0, cta_tile_dim1, cta_tile_dim2],
        swizzle_mode=swizzle_mode,
    ](ctx, src.device_tensor())

    ctx.synchronize()

    print("src layout:", materialize[src_layout]())
    print("cta tile layout:", materialize[cta_tile_layout]())
    print("desc shape:", type_of(tma_tensor).desc_shape)

    comptime kernel = test_tma_3d_load_kernel[
        type_of(tma_tensor).dtype,
        dst_layout,  # dst layout
        type_of(tma_tensor).tile_shape,  # cta_tile
        type_of(tma_tensor).desc_shape,  # desc_tile
        smem_tile_layout,  # smem layout,
        dst_origin=origin_of(dst),
    ]
    ctx.enqueue_function[kernel](
        dst.device_tensor(),
        tma_tensor,
        grid_dim=(
            src_dim2 // cta_tile_dim2,
            src_dim1 // cta_tile_dim1,
            src_dim0 // cta_tile_dim0,
        ),
        block_dim=(1),
    )

    dst.to_host()
    var src_host = src.host_tensor()
    var dst_host = dst.host_tensor()

    comptime swizzle = make_swizzle[dtype, swizzle_mode]()

    comptime cta_tile_size = cta_tile_layout.size()

    comptime desc_tile_dim0 = Int(
        type_of(tma_tensor).desc_shape.Ts[0].static_value
    )
    comptime desc_tile_dim1 = Int(
        type_of(tma_tensor).desc_shape.Ts[1].static_value
    )
    comptime desc_tile_dim2 = Int(
        type_of(tma_tensor).desc_shape.Ts[2].static_value
    )

    comptime desc_tile_size = desc_tile_dim1 * desc_tile_dim2

    var desc_tile = stack_allocation[dtype=dtype, alignment=align_of[dtype]()](
        row_major[desc_tile_dim1, desc_tile_dim2]()
    )
    var desc_flat = desc_tile.coalesce()

    var dest_ptr = dst_host.unsafe_ptr()
    for dest_tile_z in range(src_dim0 // cta_tile_dim0):
        for dest_tile_y in range(src_dim1 // cta_tile_dim1):
            for dest_tile_x in range(src_dim2 // cta_tile_dim2):
                for x in range(cta_tile_dim2 // desc_tile_dim2):
                    for y in range(cta_tile_dim1 // desc_tile_dim1):
                        for z in range(cta_tile_dim0):
                            var src_tile = src_host.tile[
                                1, desc_tile_dim1, desc_tile_dim2
                            ](
                                Coord(
                                    dest_tile_z * cta_tile_dim0 + z,
                                    dest_tile_y + y,
                                    dest_tile_x + x,
                                ),
                            )

                            desc_tile.copy_from(src_tile)

                            for i in range(desc_tile_size):
                                var desc_idx = swizzle(i)
                                assert_equal(
                                    desc_flat[desc_idx],
                                    dest_ptr.unsafe_offset(i)[],
                                )

                            dest_ptr = dest_ptr.unsafe_offset(desc_tile_size)

    _ = src^
    _ = dst^


def main() raises:
    with DeviceContext() as ctx:
        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 8, 8](),
            cta_tile_layout=row_major[1, 8, 8](),
            smem_tile_layout=row_major[1, 8, 8](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 8](),
            cta_tile_layout=row_major[2, 8, 8](),
            smem_tile_layout=row_major[2, 8, 8](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 32, 8](),
            cta_tile_layout=row_major[2, 32, 8](),
            smem_tile_layout=row_major[2, 32, 8](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 16](),
            cta_tile_layout=row_major[2, 8, 8](),
            smem_tile_layout=row_major[2, 8, 8](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 16](),
            cta_tile_layout=row_major[2, 8, 16](),
            smem_tile_layout=row_major[2, 8, 16](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 8, 16](),
            cta_tile_layout=row_major[2, 8, 16](),
            smem_tile_layout=row_major[2, 8, 16](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 64](),
            cta_tile_layout=row_major[2, 16, 64](),
            smem_tile_layout=row_major[2, 16, 64](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_128B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 64](),
            cta_tile_layout=row_major[2, 8, 64](),
            smem_tile_layout=row_major[2, 8, 64](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_128B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 32, 64](),
            cta_tile_layout=row_major[2, 32, 64](),
            smem_tile_layout=row_major[2, 32, 64](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_128B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 8, 128](),
            cta_tile_layout=row_major[2, 8, 128](),
            smem_tile_layout=row_major[2, 8, 128](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_128B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 32](),
            cta_tile_layout=row_major[2, 16, 32](),
            smem_tile_layout=row_major[2, 16, 32](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_64B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 32](),
            cta_tile_layout=row_major[2, 8, 32](),
            smem_tile_layout=row_major[2, 8, 32](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_64B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 32, 32](),
            cta_tile_layout=row_major[2, 32, 32](),
            smem_tile_layout=row_major[2, 32, 32](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_64B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 8, 64](),
            cta_tile_layout=row_major[2, 8, 64](),
            smem_tile_layout=row_major[2, 8, 64](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_64B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 16](),
            cta_tile_layout=row_major[2, 16, 16](),
            smem_tile_layout=row_major[2, 16, 16](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_32B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 16, 16](),
            cta_tile_layout=row_major[2, 8, 16](),
            smem_tile_layout=row_major[2, 8, 16](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_32B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 32, 16](),
            cta_tile_layout=row_major[2, 32, 16](),
            smem_tile_layout=row_major[2, 32, 16](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_32B,
        ](ctx)

        test_tma_3d_load_row_major[
            DType.bfloat16,
            src_layout=row_major[4, 8, 32](),
            cta_tile_layout=row_major[2, 8, 32](),
            smem_tile_layout=row_major[2, 8, 32](),
            swizzle_mode=TensorMapSwizzle.SWIZZLE_32B,
        ](ctx)
