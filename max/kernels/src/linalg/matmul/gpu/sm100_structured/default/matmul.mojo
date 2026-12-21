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
"""SM100 Matmul CPU entry points - TMA setup and kernel launch wrappers.

This module contains the CPU-side code for SM100 matrix multiplication:
- TMA descriptor creation
- Kernel instantiation and launch via ctx.enqueue_function

All GPU code (kernel structs, runtime functions) is in matmul_kernels.mojo.
"""

from std.atomic import Atomic
from std.ffi import _Global, _get_global_or_null, external_call
from std.memory import alloc
from std.math import align_up, ceildiv
from std.sys import size_of

from comm import Signal
from max.gpu.host import DeviceBuffer, DeviceContext, GridBlockLaunchConfig
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.primitives.grid_controls import pdl_launch_attributes, PDLLevel
from layout import (
    coord,
    Coord,
    Idx,
    DefaultEngine,
    RowMajorLayout,
    TensorLayout,
    TensorEngine,
    TileTensor,
    row_major as tt_row_major,
)
from structured_kernels.tile_types import create_tma_tile
from structured_kernels.kernel_common import _to_batched_3d

from std.utils.coord import Coord, DynamicCoord
from std.collections import OptionalReg
from std.utils.static_tuple import StaticTuple

from linalg.utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    ElementwiseOutputComputeFn,
    no_compute_fn,
    no_epilogue_fn,
)
from ..structured_kernels.config import MatmulConfig
from ..structured_kernels.tile_scheduler_splitk import (
    get_required_locks_buffer_size_bytes,
    get_num_tiles,
    splitk_k_tiles_per_split,
    SPLITK_COUNTER_SLOTS,
    SPLITK_COUNTER_STRIDE,
    SPLITK_TILE_COUNTERS,
)
from linalg.matmul.gpu.profiler import MatmulWarpSpecializationWorkSpaceManager

# Import kernel structs and GPU functions from matmul_kernels
from .matmul_kernels import (
    B200MatmulSmem,
    BlackwellMatmulSM100Kernel,
    BlackwellMatmulSM100FallbackKernel,
)


def _blackwell_matmul_tma_umma_warp_specialized[
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    EpilogueLayoutType: TensorLayout = RowMajorLayout[Int64],
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    epilogue_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            EpilogueLayoutType,
            epilogue_origin,
            Engine=EpilogueEngine,
        ]
    ] = {},
) raises:
    """Internal matmul launch for SM100 without a compute epilogue. Always
    takes rank-3 TileTensors.

    Callers must reshape rank-2 inputs to rank-3 before calling this function.
    """

    def no_c_compute_fn[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](
        idx: Coord,
        val: SIMD[dtype, width],
        c_val: SIMD[dtype, width],
    ) -> SIMD[
        dtype, width
    ]:
        return val

    _blackwell_matmul_tma_umma_warp_specialized_impl[
        transpose_b,
        config=config,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
        EpilogueLayoutType=EpilogueLayoutType,
        EpilogueEngine=EpilogueEngine,
        has_epilogue_fn=False,
        has_compute_fn=False,
        compute_fn_reads_c=False,
    ](
        c_device,
        a_device,
        b_device,
        ctx,
        no_epilogue_fn,
        no_c_compute_fn,
        epilogue_tensor,
    )


def _blackwell_matmul_tma_umma_warp_specialized_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseOutputComputeFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    EpilogueLayoutType: TensorLayout = RowMajorLayout[Int64],
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    epilogue_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    compute_fn_reads_c: Bool,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            EpilogueLayoutType,
            epilogue_origin,
            Engine=EpilogueEngine,
        ]
    ] = {},
) raises:
    """Internal matmul launch for SM100. Always takes rank-3 TileTensors.

    Creates 3D TMA descriptors and launches kernel.run_with_epilogue_fn()
    when `has_epilogue_fn` is True, kernel.run_with_compute_fn() when
    `has_compute_fn` is True, or kernel.run() otherwise. `epilogue_fn` and
    `compute_fn` are ignored unless their flag is set. `compute_fn` receives
    the prior value of `c_device` as `c_val` only when `compute_fn_reads_c`
    is True (zero otherwise), which requires a batch of 1.
    grid_dim.z = batch_size (1 for non-batched).
    """
    comptime a_type = config.a_type
    comptime b_type = config.b_type
    comptime c_type = config.c_type
    comptime assert transpose_b, "Only support transposed B"

    comptime register_based_epilogue = config.register_based_epilogue

    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    comptime BM = MMA_M // config.cta_group
    comptime BN = MMA_N // config.cta_group
    comptime BK = config.block_tile_shape[2]

    comptime assert config.cta_group in (
        1,
        2,
    ), "Only support cta_group == 1 or 2"

    comptime assert (
        config.num_pipeline_stages % config.k_group_size == 0
    ), "num_pipeline_stages must be a multiple of k_group_size"

    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "an elementwise epilogue value excludes the compute epilogue"

    comptime if config.cta_group == 2:
        comptime assert (
            MMA_M == 256 or MMA_M == 128
        ), "Only support cta_group == 2 with MMA_M == 128 or 256"
        comptime assert (MMA_M != 256) or (
            MMA_N % 16 == 0
        ), "MMA_N must be a multiple of 16 when MMA_M is 256"
        comptime assert (
            config.AB_swapped
            or MMA_M != 128
            or register_based_epilogue
            or not has_compute_fn
        ) or (MMA_N % 16 == 0), (
            "SM100 doesn't support shared memory based epilogue when MMA_M =="
            " 128 and MMA_N is not a multiple of 16"
        )
    else:
        comptime assert (
            MMA_M == 128 or MMA_M == 64
        ), "Only support MMA_M == 128 or 64 when cta_group == 1"

    comptime if c_type == .float32:
        comptime assert (
            a_type == b_type == .float32 or a_type == b_type == .bfloat16
        ), (
            "Only float32 and bfloat16 input types are tested for float32"
            " output dtype"
        )
        comptime assert (
            register_based_epilogue
        ), "only register-based epilogue is supported for float32 output dtype"

    # requirements for float8_e4m3fn output dtype
    comptime if c_type == .float8_e4m3fn:
        comptime assert a_type == b_type == .bfloat16, (
            "Only support bfloat16 input types is tested for float8_e4m3fn"
            " output dtype"
        )
        comptime assert (
            config.c_swizzle == TensorMapSwizzle.SWIZZLE_NONE
        ), "c_swizzle must be for float8_e4m3fn output dtype"
        comptime assert (
            (config.cta_group == 1 or MMA_M == 256) and MMA_N % 16 == 0
        ) or (
            (config.cta_group == 2 or MMA_M == 128) and MMA_N % 32 == 0
        ), "MMA_N must be a multiple of 16/32 for float8_e4m3fn output dtype"
        comptime assert register_based_epilogue, (
            "only register-based epilogue is supported for float8_e4m3fn output"
            " dtype"
        )

    comptime cluster_shape = config.cluster_shape

    var B = Int(c_device.dim[0]())
    var M = Int(c_device.dim[1]())
    var N = Int(c_device.dim[2]())
    var M_maybe_swapped = Int(a_device.dim[1]())
    var N_maybe_swapped = Int(b_device.dim[1]())
    comptime K = type_of(a_device).LayoutType.static_shape[2]

    comptime assert (
        ceildiv(K, BK) % config.k_group_size == 0
    ), "K iterations must be a multiple of k_group_size"

    comptime epilogue_is_1d = config.epilogue_is_1d

    comptime assert not (
        config.use_tma_epilogue_load and (has_compute_fn or has_epilogue_fn)
    ), "use_tma_epilogue_load is mutually exclusive with an epilogue value"

    comptime SmemType = B200MatmulSmem[
        a_type,
        b_type,
        c_type,
        transpose_b,
        config=config,
    ]
    comptime smem_size = size_of[SmemType]()

    comptime max_profiled_tiles = max_profiled_tiles_per_SM.or_else(0)
    comptime enable_profiling = max_profiled_tiles > 0

    # Instantiate kernel first -- TMA layouts are computed from config
    comptime matmul_kernel = BlackwellMatmulSM100Kernel[
        a_type,
        b_type,
        c_type,
        transpose_b,
        config=config,
        cluster_shape=config.cluster_shape,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles,
    ]

    # Create 3D TMA descriptors using kernel's primary layout types
    comptime KernelType = type_of(matmul_kernel)

    comptime a_tma_tile_shape = coord[1, BM // cluster_shape[1], BK]
    var a_tma_op = create_tma_tile[
        KernelType.ATileLayout,
        KernelType.ADescLayout,
        a_tma_tile_shape,
        swizzle_mode=config.a_swizzle,
    ](ctx, a_device)

    # fmt: off
    comptime dm_b_n = BN // (cluster_shape[0] // config.cta_group)
    comptime dm_b_m = dm_b_n if transpose_b else BK
    comptime dm_b_n2 = BK if transpose_b else dm_b_n
    comptime b_tma_tile_shape = coord[1, dm_b_m, dm_b_n2]
    var b_tma_op = create_tma_tile[
        KernelType.BTileLayout,
        KernelType.BDescLayout,
        b_tma_tile_shape,
        swizzle_mode = config.b_swizzle,
    ](ctx, b_device)

    # For MMA_M=128, output tile has 128 rows and each 64 rows belongs to one c tile.
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-b
    # Int-folded branch selection: selecting between two distinct Coord
    # *types* does not fold at comptime; selecting Ints does.
    comptime m128_1 = (
        64 if not config.AB_swapped else config.output_tile_shape[0]
    )
    comptime m128_2 = (
        config.output_tile_shape[1] if not config.AB_swapped else 64
    )
    comptime use_full_c = MMA_M == 256 or config.cta_group == 1
    comptime c_m = (
        config.output_tile_shape[0] if use_full_c else m128_1
    )
    comptime c_n = (
        config.output_tile_shape[1] if use_full_c else m128_2
    )
    comptime c_tma_tile_shape = coord[1, c_m, c_n]

    comptime assert (not config.AB_swapped) or config.c_swizzle.bytes() in (128, 16), "Only support 128B or None swizzle mode when AB_swapped is True"
    comptime c_tma_tile_shape_1 = config.c_swizzle.bytes() // size_of[c_type]()
    comptime fin_1 = (
        c_m
        if not config.AB_swapped
        else c_tma_tile_shape.Ts[1].static_value
    )
    comptime fin_2 = (
        c_n if not config.AB_swapped else c_tma_tile_shape_1
    )
    comptime c_tma_tile_shape_final = coord[1, fin_1, fin_2]

    var c_tma_op = create_tma_tile[
        KernelType.CTileLayout,
        KernelType.CDescLayout,
        c_tma_tile_shape_final,
        swizzle_mode = config.c_swizzle,
    ](ctx, c_device)
    # fmt: on

    comptime assert (not config.use_tma_epilogue_load) or (
        c_type == .bfloat16 or (config.epilogue_is_1d and c_type == .float32)
    ), "TMA epilogue load is only supported for bfloat16 (2D) or float32 (1D)"

    # Epilogue tensor TMA descriptor (2D only; 1D uses cp.async.bulk).
    # 2D bias: epilogue tensor is 2D (M, N) in GMEM.
    #   When AB_swapped, the CTA's M/N swap, so the tile becomes (MMA_N, BM).
    # When no epilogue tensor or 1D, c_device.ptr is used as a valid
    # placeholder;
    # the descriptor is never accessed by the kernel.
    comptime epi_load_tma_tile_rows = MMA_N if config.AB_swapped else BM
    comptime epi_load_tma_tile_cols = BM if config.AB_swapped else config.output_tile_shape[
        1
    ]
    comptime epi_load_tma_tile_shape = coord[
        epi_load_tma_tile_rows, epi_load_tma_tile_cols
    ]
    comptime MutPtr = MutPointer[Scalar[c_type], MutUnsafeUntrackedOrigin]
    var epi_load_tma_ptr: MutPtr
    var epi_load_tma_rows: Int
    var epi_load_tma_cols: Int
    comptime if config.use_tma_epilogue_load and not epilogue_is_1d:
        var epi_tt = epilogue_tensor.value()
        epi_load_tma_ptr = rebind[MutPtr](epi_tt.unsafe_ptr())
        epi_load_tma_rows = Int(epi_tt.dim(0))
        epi_load_tma_cols = Int(epi_tt.dim(1))
    else:
        epi_load_tma_ptr = rebind[MutPtr](c_device.unsafe_ptr())
        epi_load_tma_rows = epi_load_tma_tile_rows
        epi_load_tma_cols = epi_load_tma_tile_cols

    var epi_load_2d = TileTensor(
        epi_load_tma_ptr,
        tt_row_major(Coord(epi_load_tma_rows, epi_load_tma_cols)),
    )
    var epi_load_tma_op = create_tma_tile[
        KernelType.EpilogueLoadTileLayout,
        KernelType.EpilogueLoadDescLayout,
        epi_load_tma_tile_shape,
        swizzle_mode=config.epi_load_swizzle,
    ](ctx, epi_load_2d)

    # 1D bias: pass raw TileTensor to kernel (cp.async.bulk, no TMA descriptor).
    # For non-1D, a placeholder dangling pointer is used (never accessed).
    comptime ImmutPtr = ImmPointer[Scalar[c_type], ImmUnsafeUntrackedOrigin]
    var bias_1d_ptr: ImmutPtr
    comptime if epilogue_is_1d:
        bias_1d_ptr = rebind[ImmutPtr](epilogue_tensor.value().unsafe_ptr())
    else:
        bias_1d_ptr = rebind[ImmutPtr](c_device.unsafe_ptr())
    var bias_1d_tile = KernelType.Bias1DTile(
        bias_1d_ptr,
        KernelType.Bias1DTileLayout,
    )

    var grid_dim = (
        align_up(ceildiv(M_maybe_swapped, BM), cluster_shape[0]),
        align_up(ceildiv(N_maybe_swapped, MMA_N), cluster_shape[1]),
        B,
    )

    var cluster_dim = StaticTuple[Int32, 3](
        Int32(ceildiv(grid_dim[0], cluster_shape[0])),
        Int32(ceildiv(grid_dim[1], cluster_shape[1])),
        1,
    )

    var mnk = StaticTuple[UInt32, 3](UInt32(M), UInt32(N), UInt32(K))

    var workspace: Span[UInt64, MutUnsafeUntrackedOrigin]

    comptime if enable_profiling:
        workspace = MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].get_workspace(ctx)
    else:
        workspace = {}

    # This is wrapped in an Array to match reduce-scatter friendly kernel interface
    var c_tma_ops: Array[type_of(c_tma_op), 1] = [c_tma_op]
    var rank_sigs: Optional[
        Array[
            MutPointer[Signal, MutAnyOrigin],
            KernelType.num_c_tma_descriptors,
        ]
    ] = None
    comptime if has_epilogue_fn:
        comptime kernel = matmul_kernel.run_with_epilogue_fn[EpilogueFnType]
        ctx.enqueue_function[kernel](
            a_tma_op,
            b_tma_op,
            c_tma_ops,
            epi_load_tma_op,
            bias_1d_tile,
            cluster_dim,
            mnk,
            workspace,
            execution_config=GridBlockAttributeLaunchConfig(
                grid_dim=grid_dim,
                block_dim=KernelType.NUM_THREADS,
                shared_mem_bytes=smem_size,
                attributes=pdl_launch_attributes(pdl_level),
            ),
            host_args=(epilogue_fn,),
        )
    elif has_compute_fn:
        # Passing `c_device` to the same call as this closure would alias
        # the capture.
        def compute_with_c[
            dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[dtype, width]) {
            var compute_fn, var c_device
        } -> SIMD[dtype, width]:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            var c_val = SIMD[dtype, width](0)
            comptime if compute_fn_reads_c:
                c_val = c_device.load[width=width]((0, idx[0], idx[1])).cast[
                    dtype
                ]()
            return compute_fn[dtype, width, alignment=alignment](
                idx, val, c_val
            )

        # `host_args` copies the closure at host layout: the kernel is
        # compiled against its type itself, not a device encoding.
        comptime kernel = matmul_kernel.run_with_compute_fn[
            type_of(compute_with_c)
        ]
        ctx.enqueue_function[kernel](
            a_tma_op,
            b_tma_op,
            c_tma_ops,
            epi_load_tma_op,
            bias_1d_tile,
            cluster_dim,
            mnk,
            workspace,
            rank_sigs,
            Int32(0),
            execution_config=GridBlockAttributeLaunchConfig(
                grid_dim=grid_dim,
                block_dim=KernelType.NUM_THREADS,
                shared_mem_bytes=smem_size,
                attributes=pdl_launch_attributes(pdl_level),
            ),
            host_args=(compute_with_c,),
        )
    else:
        comptime kernel = matmul_kernel.run
        ctx.enqueue_function[kernel](
            a_tma_op,
            b_tma_op,
            c_tma_ops,
            epi_load_tma_op,
            bias_1d_tile,
            cluster_dim,
            mnk,
            workspace,
            rank_sigs,
            Int32(0),
            execution_config=GridBlockAttributeLaunchConfig(
                grid_dim=grid_dim,
                block_dim=KernelType.NUM_THREADS,
                shared_mem_bytes=smem_size,
                attributes=pdl_launch_attributes(pdl_level),
            ),
        )

    comptime if enable_profiling:
        ctx.synchronize()
        MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].dump_workspace_as_csv(ctx, workspace, "profile")


def blackwell_matmul_tma_umma_warp_specialized[
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    EpilogueLayoutType: TensorLayout = RowMajorLayout[Int64, Int64],
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    epilogue_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            EpilogueLayoutType,
            epilogue_origin,
            Engine=EpilogueEngine,
        ]
    ] = {},
) raises:
    """Public entry point for SM100 matmul (non-batched, rank-2 inputs).

    Split-K uses separate 2D path. Non-split-K delegates to
    blackwell_batched_matmul_tma_umma_warp_specialized which handles
    _to_batched_3d wrapping and AB_swapped dispatch.

    Parameters:
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).
        EpilogueLayoutType: Layout type of the epilogue tensor (defaults to
            RowMajorLayout[Int64, Int64]).
        EpilogueEngine: Engine of the epilogue tensor (defaults to
            DefaultEngine[element_width=1]).
        epilogue_origin: Origin of the epilogue tensor (inferred from
            `epilogue_tensor`).
    Args:
        c_device: Output TileTensor of shape (M, N).
        a_device: LHS TileTensor of shape (M, K).
        b_device: RHS TileTensor of shape (N, K) (transposed).
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
        epilogue_tensor: Optional epilogue tensor (for example, bias) consumed
            by the epilogue lambda (defaults to None).
    """
    comptime if config.num_split_k > 1:
        comptime if config.AB_swapped:
            comptime new_config = config.swap_AB_type()

            # When both A and B are K-major, then the matrix multiplication
            # math is C = A @ B'. If we swap A and B, we have D = B @ A'.
            # Note that D' = (B @ A')' = A'' @ B' = A @ B' which is the same
            # as the original math. Therefore, when we swap A and B, we need
            # to transpose the result for consistency and correctness.
            _blackwell_matmul_tma_umma_warp_specialized_split_k[
                transpose_b,
                config=new_config,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                pdl_level=pdl_level,
            ](c_device, b_device, a_device, ctx)
        else:
            _blackwell_matmul_tma_umma_warp_specialized_split_k[
                transpose_b,
                config=config,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                pdl_level=pdl_level,
            ](c_device, a_device, b_device, ctx)
    else:
        comptime if config.use_tma_epilogue_load:
            blackwell_batched_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](
                c_device,
                a_device,
                b_device,
                ctx,
                epilogue_tensor=epilogue_tensor,
            )
        else:
            blackwell_batched_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](c_device, a_device, b_device, ctx)


def blackwell_matmul_tma_umma_warp_specialized[
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    EpilogueLayoutType: TensorLayout = RowMajorLayout[Int64, Int64],
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    epilogue_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
    has_compute_fn: Bool = True,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            EpilogueLayoutType,
            epilogue_origin,
            Engine=EpilogueEngine,
        ]
    ] = {},
) raises:
    """SM100 matmul (non-batched, rank-2 inputs) with a compute epilogue
    closure.

    Same as the overload without `compute_fn`, plus a runtime unified closure
    applied to each output value before it is stored. Its captures, and the
    origins they carry, stay live until the launch is enqueued, so a buffer
    the epilogue reads cannot be destroyed before the kernel runs. Split-K
    configs are not supported with a compute epilogue.

    Parameters:
        ComputeFnType: Type of the compute epilogue closure.
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).
        EpilogueLayoutType: Layout type of the epilogue tensor (defaults to
            RowMajorLayout[Int64, Int64]).
        EpilogueEngine: Engine of the epilogue tensor (defaults to
            DefaultEngine[element_width=1]).
        epilogue_origin: Origin of the epilogue tensor (inferred from
            `epilogue_tensor`).
        has_compute_fn: Whether to apply `compute_fn`. When False,
            `compute_fn` is ignored and this is the overload without it
            (defaults to True).

    Args:
        c_device: Output TileTensor of shape (M, N).
        a_device: LHS TileTensor of shape (M, K).
        b_device: RHS TileTensor of shape (N, K) (transposed).
        compute_fn: Element-wise epilogue applied to each output value.
            Signature: `def[dtype, width, *, alignment](Coord, SIMD)
            -> SIMD`, with coordinates in the (M, N) output.
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
        epilogue_tensor: Optional epilogue tensor (for example, bias) consumed
            by the epilogue lambda (defaults to None).
    """
    comptime if not has_compute_fn:
        blackwell_matmul_tma_umma_warp_specialized[
            transpose_b,
            config=config,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            EpilogueLayoutType=EpilogueLayoutType,
            EpilogueEngine=EpilogueEngine,
        ](c_device, a_device, b_device, ctx, epilogue_tensor)
    else:
        comptime assert (
            type_of(c_device).rank == 2
        ), "the compute epilogue value overload takes rank-2 inputs"
        comptime assert (
            config.num_split_k == 1
        ), "split-K does not support a compute epilogue value"

        def compute_ignoring_c[
            dtype: DType, width: SIMDLength, *, alignment: Int
        ](
            idx: Coord,
            val: SIMD[dtype, width],
            c_val: SIMD[dtype, width],
        ) {
            var compute_fn
        } -> SIMD[dtype, width]:
            return compute_fn[dtype, width, alignment=alignment](idx, val)

        comptime if config.AB_swapped:
            comptime new_config = config.swap_AB_type()
            comptime SwappedEpilogue = OptionalReg[
                TileTensor[
                    new_config.c_type,
                    EpilogueLayoutType,
                    epilogue_origin,
                    Engine=EpilogueEngine,
                ]
            ]
            _blackwell_matmul_tma_umma_warp_specialized_impl[
                transpose_b,
                config=new_config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                EpilogueLayoutType=EpilogueLayoutType,
                EpilogueEngine=EpilogueEngine,
                has_epilogue_fn=False,
                has_compute_fn=True,
                compute_fn_reads_c=False,
            ](
                _to_batched_3d(c_device),
                _to_batched_3d(b_device),
                _to_batched_3d(a_device),
                ctx,
                no_epilogue_fn,
                compute_ignoring_c,
                rebind[SwappedEpilogue](epilogue_tensor),
            )
        else:
            _blackwell_matmul_tma_umma_warp_specialized_impl[
                transpose_b,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                EpilogueLayoutType=EpilogueLayoutType,
                EpilogueEngine=EpilogueEngine,
                has_epilogue_fn=False,
                has_compute_fn=True,
                compute_fn_reads_c=False,
            ](
                _to_batched_3d(c_device),
                _to_batched_3d(a_device),
                _to_batched_3d(b_device),
                ctx,
                no_epilogue_fn,
                compute_ignoring_c,
                epilogue_tensor,
            )


def blackwell_matmul_tma_umma_warp_specialized[
    ComputeFnType: ElementwiseOutputComputeFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """SM100 matmul (non-batched, rank-2 inputs) with a compute epilogue
    closure that also reads the prior output.

    Same as the `ElementwiseComputeFn` overload, but `compute_fn` also
    receives the value of `c_device` before the matmul writes it. Split-K and
    `use_tma_epilogue_load` configs are not supported.

    Parameters:
        ComputeFnType: Type of the compute epilogue closure.
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).

    Args:
        c_device: Output TileTensor of shape (M, N).
        a_device: LHS TileTensor of shape (M, K).
        b_device: RHS TileTensor of shape (N, K) (transposed).
        compute_fn: Element-wise epilogue applied to each output value.
            Signature: `def[dtype, width, *, alignment](Coord, SIMD,
            SIMD) -> SIMD`, called as `compute_fn(idx, val, c_val)` with
            coordinates in the (M, N) output and `c_val` the value of
            `c_device` at `idx` before the matmul writes it.
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
    """
    comptime assert (
        type_of(c_device).rank == 2
    ), "the compute epilogue value overload takes rank-2 inputs"
    comptime assert (
        config.num_split_k == 1
    ), "split-K does not support a compute epilogue value"

    comptime if config.AB_swapped:
        _blackwell_matmul_tma_umma_warp_specialized_impl[
            transpose_b,
            config=config.swap_AB_type(),
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=False,
            has_compute_fn=True,
            compute_fn_reads_c=True,
        ](
            _to_batched_3d(c_device),
            _to_batched_3d(b_device),
            _to_batched_3d(a_device),
            ctx,
            no_epilogue_fn,
            compute_fn,
        )
    else:
        _blackwell_matmul_tma_umma_warp_specialized_impl[
            transpose_b,
            config=config,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=False,
            has_compute_fn=True,
            compute_fn_reads_c=True,
        ](
            _to_batched_3d(c_device),
            _to_batched_3d(a_device),
            _to_batched_3d(b_device),
            ctx,
            no_epilogue_fn,
            compute_fn,
        )


def blackwell_matmul_tma_umma_warp_specialized[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """SM100 matmul (non-batched, rank-2 inputs) that stores its output
    through an elementwise epilogue closure.

    Same as the overload taking the output shape, which it calls with the
    shape of `c_device`.

    Parameters:
        EpilogueFnType: Type of the elementwise epilogue closure.
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).

    Args:
        c_device: Output TileTensor of shape (M, N); only its shape is used.
        a_device: LHS TileTensor of shape (M, K).
        b_device: RHS TileTensor of shape (N, K) (transposed).
        epilogue_fn: Stores each output value. Signature:
            `def[dtype, width, *, alignment](Coord, SIMD)`, with
            coordinates in the (M, N) output.
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
    """
    comptime assert (
        type_of(c_device).rank == 2
    ), "the elementwise epilogue value overload takes rank-2 inputs"
    blackwell_matmul_tma_umma_warp_specialized[
        transpose_b,
        config=config,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
    ](
        (Int(c_device.dim[0]()), Int(c_device.dim[1]())),
        a_device,
        b_device,
        epilogue_fn,
        ctx,
    )


def blackwell_matmul_tma_umma_warp_specialized[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_shape: Tuple[Int, Int],
    a_device: TileTensor,
    b_device: TileTensor,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """SM100 matmul (non-batched, rank-2 inputs) that stores its output
    through an elementwise epilogue closure, given only the output shape.

    The epilogue is a runtime unified closure that owns the store, so it can
    capture the output tensor itself. Its captures, and the origins they
    carry, stay live until the launch is enqueued. Split-K and
    `use_tma_epilogue_load` configs are not supported.

    Parameters:
        EpilogueFnType: Type of the elementwise epilogue closure.
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).

    Args:
        c_shape: Output shape (M, N).
        a_device: LHS TileTensor of shape (M, K).
        b_device: RHS TileTensor of shape (N, K) (transposed).
        epilogue_fn: Stores each output value. Signature:
            `def[dtype, width, *, alignment](Coord, SIMD)`, with
            coordinates in the (M, N) output.
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
    """
    comptime assert (
        config.num_split_k == 1
    ), "split-K does not support an elementwise epilogue value"

    # The epilogue owns every store, so the kernel never dereferences C's
    # TMA descriptor; it is encoded over a null address. A pointer derived
    # from `a_device` or `b_device` would alias them in the launch call.
    var c_ptr: Optional[
        MutPointer[Scalar[config.c_type], MutUnsafeUntrackedOrigin]
    ] = None
    var c_shape_only = TileTensor(
        c_ptr._unsafe_nullable(),
        tt_row_major(Coord(1, c_shape[0], c_shape[1])),
    )

    def no_c_compute_fn[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](
        idx: Coord,
        val: SIMD[dtype, width],
        c_val: SIMD[dtype, width],
    ) -> SIMD[
        dtype, width
    ]:
        return val

    comptime if config.AB_swapped:
        _blackwell_matmul_tma_umma_warp_specialized_impl[
            transpose_b,
            config=config.swap_AB_type(),
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=True,
            has_compute_fn=False,
            compute_fn_reads_c=False,
        ](
            c_shape_only,
            _to_batched_3d(b_device),
            _to_batched_3d(a_device),
            ctx,
            epilogue_fn,
            no_c_compute_fn,
        )
    else:
        _blackwell_matmul_tma_umma_warp_specialized_impl[
            transpose_b,
            config=config,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=True,
            has_compute_fn=False,
            compute_fn_reads_c=False,
        ](
            c_shape_only,
            _to_batched_3d(a_device),
            _to_batched_3d(b_device),
            ctx,
            epilogue_fn,
            no_c_compute_fn,
        )


def splitk_grid(
    a_rows: Int,
    b_rows: Int,
    block_m: Int,
    mma_n: Int,
    cluster_m: Int,
    cluster_n: Int,
    num_split_k: Int,
) -> Tuple[Int, Int, Int]:
    """Returns the split-K launcher's grid: one CTA per output tile and split.

    Args:
        a_rows: Rows of the A operand the kernel loads (B's rows when A and B
            are swapped).
        b_rows: Rows of the B operand the kernel loads.
        block_m: Block tile rows along A (`MMA_M // cta_group`).
        mma_n: MMA tile columns along B.
        cluster_m: Cluster extent along A.
        cluster_n: Cluster extent along B.
        num_split_k: Number of K splits.

    Returns:
        The grid as (A tiles, B tiles, splits).
    """
    return (
        align_up(ceildiv(a_rows, block_m), cluster_m),
        align_up(ceildiv(b_rows, mma_n), cluster_n),
        num_split_k,
    )


comptime _SPLITK_WORKSPACE_BYTES = 32 << 20
"""Per-context split-K partials; larger requests allocate per call."""

comptime _SPLITK_MAX_DEVICES = 64
"""Devices whose contexts get split-K counter slots."""


def _new_splitk_slot_counts() -> Array[Int64, _SPLITK_MAX_DEVICES]:
    return Array[Int64, _SPLITK_MAX_DEVICES](fill=0)


comptime _SPLITK_SLOT_COUNTS = _Global[
    "LINALG_SM100_SPLITK_SLOT_COUNTS", _new_splitk_slot_counts
]
"""Counter slots handed out so far, per device."""


@fieldwise_init
struct _SplitKContext(ImplicitlyCopyable, Movable):
    """A device context's parallel split-K state."""

    var workspace: Optional[Pointer[UInt8, MutUnsafeUntrackedOrigin]]
    """The context's persistent fp32 partials; none without a slot."""
    var slot: Int
    """The context's slot in each kernel's counter global, or -1."""


def _splitk_context(
    ctx: DeviceContext, with_workspace: Bool = True
) raises -> _SplitKContext:
    """Returns the context's parallel split-K state, creating it on first use.

    Each device context launches on its own stream, so each takes its own
    counter slot (`SPLITK_COUNTER_SLOTS` per device, handed out atomically)
    and its own workspace: launches on different streams share neither.
    Contexts past the last slot get slot -1, and their launches use per-call
    buffers with the counters cleared in stream order. Every launch overwrites
    the slots it reads, so the workspace needs no initialization, and nothing
    here enqueues work: a first launch recorded into a CUDA graph is safe.

    Args:
        ctx: The device context.
        with_workspace: Whether to create the persistent workspace. A caller
            that keeps its partials in a kernel global needs only the slot.

    Returns:
        The state; it lives as long as the process.
    """
    var key = String(
        "LINALG_SM100_SPLITK_",
        ctx.device().id,
        "_",
        ctx._identity(),
    )
    var cached = _get_global_or_null(key)
    if case .some(ptr) = cached:
        var state = ptr.unsafe_bitcast[_SplitKContext]()
        if with_workspace and state[].slot >= 0 and not state[].workspace:
            var buf = ctx.enqueue_create_buffer[DType.uint8](
                _SPLITK_WORKSPACE_BYTES
            )
            state[].workspace = buf.take_ptr()
        return state[]
    var slot = -1
    var device = ctx.device().id
    if device < _SPLITK_MAX_DEVICES:
        var counts = _SPLITK_SLOT_COUNTS.get_or_create_ptr()
        var taken = Int(
            Atomic[Int64].fetch_add(counts[].ptr().unsafe_offset(device), 1)
        )
        if taken < SPLITK_COUNTER_SLOTS:
            slot = taken
    var workspace = Optional[Pointer[UInt8, MutUnsafeUntrackedOrigin]]()
    if slot >= 0 and with_workspace:
        var buf = ctx.enqueue_create_buffer[DType.uint8](
            _SPLITK_WORKSPACE_BYTES
        )
        workspace = buf.take_ptr()
    var state = alloc[_SplitKContext]({length = 1}).unsafe_leak()
    state.unsafe_write(_SplitKContext(workspace, slot))
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(key), state.unsafe_bitcast[NoneType]()
    )
    return state[]


def _get_splitk_scratch(ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    """Returns a non-owning view of the context's split-K workspace.

    Args:
        ctx: The device context.

    Returns:
        The workspace.

    Raises:
        If the context has no counter slot, and so no persistent workspace.
    """
    var state = _splitk_context(ctx)
    if state.slot < 0:
        raise Error("this context has no split-K counter slot")
    return DeviceBuffer[DType.uint8](
        ctx, state.workspace.value(), _SPLITK_WORKSPACE_BYTES, owning=False
    )


def _blackwell_matmul_tma_umma_warp_specialized_split_k[
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    pdl_level: PDLLevel = PDLLevel(),
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    ctx: DeviceContext,
) raises:
    comptime a_type = config.a_type
    comptime b_type = config.b_type
    comptime c_type = config.c_type
    comptime assert transpose_b, "Only support transposed B"

    comptime register_based_epilogue = config.register_based_epilogue

    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    comptime BM = MMA_M // config.cta_group
    comptime BN = MMA_N // config.cta_group
    comptime BK = config.block_tile_shape[2]

    comptime assert (
        not config.use_tma_epilogue_load
    ), "Split-K does not support the TMA epilogue load (fused bias/residual)"
    comptime assert config.cta_group in (
        1,
        2,
    ), "Only support cta_group == 1 or 2"

    comptime if config.cta_group == 2:
        comptime assert (
            MMA_M == 256 or MMA_M == 128
        ), "Only support cta_group == 2 with MMA_M == 128 or 256"
        comptime assert (MMA_M != 256) or (
            MMA_N % 16 == 0
        ), "MMA_N must be a multiple of 16 when MMA_M is 256"

        # transpose_c => MMA_M == 256 is the same as (not transpose_c) or MMA_M == 256
        comptime assert (
            not config.AB_swapped
        ) or MMA_M == 256, "swapAB is only supported for MMA_M == 256"

    else:
        comptime assert (
            MMA_M == 128 or MMA_M == 64
        ), "Only support MMA_M == 128 or 64 when cta_group == 1"

    comptime cluster_shape = config.cluster_shape

    var M = Int(c_device.dim[0]())
    var N = Int(c_device.dim[1]())
    var M_maybe_swapped = Int(a_device.dim[0]())
    var N_maybe_swapped = Int(b_device.dim[0]())
    comptime K = type_of(a_device).LayoutType.static_shape[1]

    comptime assert (
        ceildiv(K, BK) % config.k_group_size == 0
    ), "K iterations must be a multiple of k_group_size"

    comptime assert (
        config.num_pipeline_stages % config.k_group_size == 0
    ), "num_pipeline_stages must be a multiple of k_group_size"

    comptime total_k_tiles = ceildiv(K, BK)
    comptime k_tiles_per_split = splitk_k_tiles_per_split(
        total_k_tiles, config.num_split_k, config.k_group_size
    )
    comptime assert (
        config.num_split_k - 1
    ) * k_tiles_per_split < total_k_tiles, (
        "num_split_k leaves an empty split for this K and k_group_size;"
        " lower num_split_k"
    )

    comptime SmemType = B200MatmulSmem[
        a_type, b_type, c_type, transpose_b, config=config
    ]
    comptime smem_size = size_of[SmemType]()

    comptime max_profiled_tiles = max_profiled_tiles_per_SM.or_else(0)
    comptime enable_profiling = max_profiled_tiles > 0

    # Instantiate kernel first -- TMA layouts are computed from config
    comptime matmul_kernel = BlackwellMatmulSM100Kernel[
        a_type,
        b_type,
        c_type,
        transpose_b,
        config=config,
        cluster_shape=config.cluster_shape,
        max_profiled_tiles_per_SM=max_profiled_tiles,
        pdl_level=pdl_level,
    ]

    # Create 2D TMA descriptors using kernel's _splitk layout types
    comptime KernelType = type_of(matmul_kernel)

    var a_tma_op = create_tma_tile[
        KernelType.ATileLayout_splitk,
        KernelType.ADescLayout_splitk,
        coord[BM // cluster_shape[1], BK],
        swizzle_mode=config.a_swizzle,
    ](ctx, a_device)

    var b_tma_op = create_tma_tile[
        KernelType.BTileLayout_splitk,
        KernelType.BDescLayout_splitk,
        coord[
            BN // (cluster_shape[0] // config.cta_group) if transpose_b else BK,
            BK if transpose_b else BN // (cluster_shape[0] // config.cta_group),
        ],
        swizzle_mode=config.b_swizzle,
    ](ctx, b_device)

    # For MMA_M=128, output tile has 128 rows and each 64 rows belongs to one c tile.
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-b
    comptime sk_m128_m = (
        64 if not config.AB_swapped else config.output_tile_shape[0]
    )
    comptime sk_m128_n = (
        config.output_tile_shape[1] if not config.AB_swapped else 64
    )
    comptime sk_use_full = MMA_M == 256 or config.cta_group == 1
    comptime sk_m = (config.output_tile_shape[0] if sk_use_full else sk_m128_m)
    comptime sk_n = (config.output_tile_shape[1] if sk_use_full else sk_m128_n)
    comptime c_tma_tile_shape = coord[sk_m, sk_n]

    # c_swizzle is set to 32B mode when swapAB is enabled so we need to adjust
    # the tile shape with 128B swizzle mode, there should always be 64 elements
    # on the contiguous dim.
    comptime c_tma_tile_shape_1 = config.c_swizzle.bytes() // size_of[c_type]()
    comptime sk_fin_m = (
        sk_m if not config.AB_swapped else c_tma_tile_shape.Ts[0].static_value
    )
    comptime sk_fin_n = (sk_n if not config.AB_swapped else c_tma_tile_shape_1)
    var c_tma_op = create_tma_tile[
        KernelType.CTileLayout_splitk,
        KernelType.CDescLayout_splitk,
        coord[sk_fin_m, sk_fin_n],
        swizzle_mode=config.c_swizzle,
    ](ctx, c_device)

    # Get the split-K kernel entry point.
    # Reduction TileTensor layout: shape = (UNKNOWN, BM, MMA_N),
    # strides = (BM*MMA_N, MMA_N, 1) -- all strides are static.
    comptime ReductionTTLayout = type_of(reduction_tensor).LayoutType
    comptime kernel = matmul_kernel.run_splitk[
        ReductionTTLayout, type_of(reduction_tensor).Engine
    ]

    var grid_dim = splitk_grid(
        M_maybe_swapped,
        N_maybe_swapped,
        BM,
        MMA_N,
        cluster_shape[0],
        cluster_shape[1],
        config.num_split_k,
    )

    var cluster_dim = StaticTuple[Int32, 3](
        Int32(ceildiv(grid_dim[0], cluster_shape[0])),
        Int32(ceildiv(grid_dim[1], cluster_shape[1])),
        1,
    )

    # TODO: integrate with existing enums
    comptime load_warps = 1
    comptime mma_warps = 1
    comptime scheduler_warps = 1
    comptime epilogue_warps = 4

    var mnk = StaticTuple[UInt32, 3](UInt32(M), UInt32(N), UInt32(K))

    var workspace: Span[UInt64, MutUnsafeUntrackedOrigin]

    # The kernel indexes the workspace and locks over the launch grid, which
    # is built from the swapped dims when AB_swapped; size them the same way.
    var output_tiles = get_num_tiles(
        (M_maybe_swapped, N_maybe_swapped, K),
        (BM, MMA_N, BK),
        (Int(cluster_shape[0]), Int(cluster_shape[1])),
    )
    var num_output_tiles = output_tiles[0] * output_tiles[1]
    var lock_buffer_size_bytes = get_required_locks_buffer_size_bytes[
        config.accum_type
    ](
        (M_maybe_swapped, N_maybe_swapped, K),
        (BM, MMA_N, BK),
        (Int(cluster_shape[0]), Int(cluster_shape[1])),
    )

    # The parallel reduction gives every split its own slot and keeps its
    # tile counters, device globals of the kernel, at zero between launches,
    # so it runs on a per-device workspace with nothing to clear. The serial
    # lock chain shares one slot per tile and clears its locks every call.
    comptime parallel = KernelType.parallel_splitk
    comptime slots_per_tile = config.num_split_k if parallel else 1
    # The parallel reduction indexes tiles by the grid, which tiles the
    # swapped operands when A and B are swapped.
    var reduction_tiles = num_output_tiles
    comptime if parallel:
        reduction_tiles = grid_dim[0] * grid_dim[1]
    var workspace_elems = reduction_tiles * slots_per_tile * BM * MMA_N
    var workspace_bytes = workspace_elems * size_of[config.accum_type]()
    var locks_buffer: DeviceBuffer[DType.uint8]
    var reduction_workspace: DeviceBuffer[config.accum_type]
    var counter_slot = -1
    # The parallel reduction stores C itself; a 32-bit row stride keeps its
    # store addressing in one register.
    var c_row_stride = Int(c_device.dynamic_stride(0))
    comptime if parallel:
        if c_row_stride > Int(UInt32.max):
            raise Error(
                (
                    "split-K parallel reduction needs a row stride of C below"
                    " 2^32 elements, got "
                ),
                c_row_stride,
            )
        var ctas = grid_dim[0] * grid_dim[1] * grid_dim[2]
        var resident = ctx.device().multiprocessor_count()
        if ctas > resident:
            raise Error(
                "split-K parallel reduction needs every CTA resident: grid of ",
                ctas,
                " CTAs on ",
                resident,
                " SMs",
            )
        if reduction_tiles > SPLITK_TILE_COUNTERS:
            raise Error(
                "split-K parallel reduction has ",
                SPLITK_TILE_COUNTERS,
                " tile counters; the grid has ",
                reduction_tiles,
                " tiles",
            )
        var state = _splitk_context(ctx)
        counter_slot = state.slot
        if state.slot >= 0 and workspace_bytes <= _SPLITK_WORKSPACE_BYTES:
            var scratch = DeviceBuffer[DType.uint8](
                ctx,
                state.workspace.value(),
                _SPLITK_WORKSPACE_BYTES,
                owning=False,
            )
            reduction_workspace = scratch.create_sub_buffer[config.accum_type](
                0, workspace_elems
            )
        else:
            reduction_workspace = ctx.enqueue_create_buffer[config.accum_type](
                workspace_elems
            )
        if state.slot >= 0:
            # The kernel uses its context's counter slot and never reads the
            # lock buffer.
            locks_buffer = reduction_workspace.create_sub_buffer[DType.uint8](
                0, 4
            )
        else:
            locks_buffer = ctx.enqueue_create_buffer[DType.uint8](
                reduction_tiles * SPLITK_COUNTER_STRIDE * size_of[UInt32]()
            )
            ctx.enqueue_memset(locks_buffer, 0)
    else:
        locks_buffer = ctx.enqueue_create_buffer[.uint8](lock_buffer_size_bytes)
        reduction_workspace = ctx.enqueue_create_buffer[config.accum_type](
            workspace_elems
        )
        ctx.enqueue_memset(locks_buffer, 0)

    var reduction_tensor = TileTensor(
        reduction_workspace,
        tt_row_major(
            (
                Int64(reduction_tiles * slots_per_tile),
                Idx[BM],
                Idx[MMA_N],
            )
        ),
    )

    comptime if enable_profiling:
        workspace = MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].get_workspace(ctx)
    else:
        workspace = Span[UInt64, MutUnsafeUntrackedOrigin]()

    ctx.enqueue_function[kernel](
        a_tma_op,
        b_tma_op,
        c_tma_op,
        rebind[MutPointer[Scalar[c_type], MutAnyOrigin]](c_device.unsafe_ptr()),
        UInt32(c_row_stride),
        Int32(counter_slot),
        reduction_tensor,
        locks_buffer,
        cluster_dim,
        mnk,
        workspace,
        execution_config=GridBlockAttributeLaunchConfig(
            grid_dim=grid_dim,
            # 1 TMA, 1 MMA, 1 Scheduler, 4 EPILOGUE warps
            block_dim=(
                32 * (load_warps + mma_warps + scheduler_warps + epilogue_warps)
            ),
            shared_mem_bytes=smem_size,
            attributes=pdl_launch_attributes(pdl_level),
        ),
    )

    _ = reduction_workspace^
    _ = locks_buffer^

    comptime if enable_profiling:
        ctx.synchronize()
        MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].dump_workspace_as_csv(ctx, workspace, "profile")


# =============================================================================
# Batched matmul helpers and entry points
# =============================================================================


def blackwell_batched_matmul_tma_umma_warp_specialized[
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    EpilogueLayoutType: TensorLayout = RowMajorLayout[Int64, Int64],
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    epilogue_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](
    c_device: TileTensor,
    a_device: TileTensor,
    b_device: TileTensor,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            EpilogueLayoutType,
            epilogue_origin,
            Engine=EpilogueEngine,
        ]
    ] = {},
) raises:
    """Public entry point for batched SM100 BF16 matmul.

    Accepts rank-2 (non-batched, batch=1) or rank-3 (batched) TileTensors.
    Rank-2 inputs are reshaped to 3D before calling the internal function.
    Handles AB_swapped dispatch.

    Parameters:
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        config: Matmul configuration holding tile shapes, dtypes, swizzle
            modes, cluster shape, and pipeline stages.
        pdl_level: Programmatic dependent launch level for the kernel
            (defaults to PDLLevel.OVERLAP_AT_BEGINNING).
        max_profiled_tiles_per_SM: Maximum number of tiles to profile per SM;
            when set, enables kernel profiling (defaults to None).
        EpilogueLayoutType: Layout type of the epilogue tensor (defaults to
            RowMajorLayout[Int64, Int64]).
        EpilogueEngine: Engine of the epilogue tensor (defaults to
            DefaultEngine[element_width=1]).
        epilogue_origin: Origin of the epilogue tensor (inferred from
            `epilogue_tensor`).
    Args:
        c_device: Output TileTensor of shape (M, N) or (B, M, N).
        a_device: LHS TileTensor of shape (M, K) or (B, M, K).
        b_device: RHS TileTensor of shape (N, K) or (B, N, K) (transposed).
        ctx: Device context used to create TMA descriptors and enqueue the
            kernel.
        epilogue_tensor: Optional epilogue tensor (for example, bias) consumed
            by the epilogue lambda (defaults to None).
    """
    comptime if type_of(c_device).rank == 2:
        comptime if config.AB_swapped:
            comptime new_config = config.swap_AB_type()
            comptime SwappedEpilogue = OptionalReg[
                TileTensor[
                    new_config.c_type,
                    EpilogueLayoutType,
                    epilogue_origin,
                    Engine=EpilogueEngine,
                ]
            ]
            _blackwell_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=new_config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](
                _to_batched_3d(c_device),
                _to_batched_3d(b_device),
                _to_batched_3d(a_device),
                ctx,
                rebind[SwappedEpilogue](epilogue_tensor),
            )
        else:
            _blackwell_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](
                _to_batched_3d(c_device),
                _to_batched_3d(a_device),
                _to_batched_3d(b_device),
                ctx,
                epilogue_tensor,
            )
    else:
        comptime if config.AB_swapped:
            comptime new_config = config.swap_AB_type()
            comptime SwappedEpilogue = OptionalReg[
                TileTensor[
                    new_config.c_type,
                    EpilogueLayoutType,
                    epilogue_origin,
                    Engine=EpilogueEngine,
                ]
            ]
            _blackwell_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=new_config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](
                c_device,
                b_device,
                a_device,
                ctx,
                rebind[SwappedEpilogue](epilogue_tensor),
            )
        else:
            _blackwell_matmul_tma_umma_warp_specialized[
                transpose_b,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            ](
                c_device,
                a_device,
                b_device,
                ctx,
                epilogue_tensor,
            )


def matmul_sm100_fallback[
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    transpose_b: Bool,
    umma_shape: Tuple[Int, Int, Int],
    block_tile_shape: Tuple[Int, Int, Int],
    a_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    b_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    has_compute_fn: Bool = False,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    ctx: DeviceContext,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """Launches the SM100 fallback matmul kernel for unsupported shapes or dtypes.

    Uses a simple non-pipelined kernel without CLC/TMEM overhead, computing
    shared memory from the actual tile sizes rather than the hardware maximum.
    Only transposed-B, bfloat16, and float8_e4m3fn inputs are supported.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).
        c_type: Output element dtype of the result matrix.
        a_type: Input element dtype of the LHS matrix; must be
            `bfloat16` or `float8_e4m3fn`.
        b_type: Input element dtype of the RHS matrix; must equal `a_type`.
        transpose_b: Whether B is stored transposed as (N, K). Must be True.
        umma_shape: Tensor core MMA instruction shape as (M, N, K).
        block_tile_shape: CTA block tile shape as (BM, BN, BK) giving the
            tile dimensions along M, N, and K.
        a_swizzle: TMA swizzle mode for A tensor loads (defaults to
            `SWIZZLE_128B`).
        b_swizzle: TMA swizzle mode for B tensor loads (defaults to
            `SWIZZLE_128B`).
        has_compute_fn: Whether to apply `compute_fn` to each output value
            before it is stored (defaults to False).
    Args:
        c: Output TileTensor of shape (M, N).
        a: LHS TileTensor of shape (M, K).
        b: RHS TileTensor of shape (N, K) (transposed).
        ctx: Device context used to create TMA descriptors and enqueue the kernel.
        compute_fn: Element-wise epilogue applied to each output value;
            ignored unless `has_compute_fn` is True.
    """
    comptime assert transpose_b, "Only support transposed B"

    comptime assert a_type == b_type and a_type in (
        DType.bfloat16,
        DType.float8_e4m3fn,
    ), "Only support bfloat16 and float8_e4m3fn"

    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]

    # Fallback kernel needs only its A and B tiles because it's a simple
    # non-pipelined kernel without CLC/TMEM overhead.
    comptime smem_use = (
        BM * size_of[a_type]() + BN * size_of[b_type]()
    ) * BK + 24

    comptime block_dim = 128

    # Instantiate fallback kernel first (TMA layouts computed from config)
    comptime fallback_kernel = BlackwellMatmulSM100FallbackKernel[
        a_type,
        b_type,
        c_type,
        type_of(c).LayoutType,
        type_of(c).Engine,
        block_tile_shape,
        (umma_shape[0], umma_shape[1], umma_shape[2]),
        transpose_b=True,
        a_swizzle=a_swizzle,
        b_swizzle=b_swizzle,
        num_threads=block_dim,
    ]
    comptime FallbackKernelType = type_of(fallback_kernel)

    # Create TMA descriptors using kernel-derived layout types
    var a_tma_op = create_tma_tile[
        FallbackKernelType.ATileLayout,
        FallbackKernelType.ADescLayout,
        coord[BM, BK],
        swizzle_mode=a_swizzle,
    ](ctx, a)
    var b_tma_op = create_tma_tile[
        FallbackKernelType.BTileLayout,
        FallbackKernelType.BDescLayout,
        coord[
            BN if transpose_b else BK,
            BK if transpose_b else BN,
        ],
        swizzle_mode=b_swizzle,
    ](ctx, b)

    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())
    var K = Int(a.dim[1]())

    comptime if has_compute_fn:
        comptime kernel = fallback_kernel.run_with_compute_fn[ComputeFnType]
        ctx.enqueue_function[kernel](
            a_tma_op,
            b_tma_op,
            c,
            Int32(ceildiv(K, BK)),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(ceildiv(N, BN), ceildiv(M, BM)),
                block_dim=(block_dim),
                shared_mem_bytes=smem_use,
            ),
            host_args=(compute_fn,),
        )
    else:
        comptime kernel = fallback_kernel.run
        ctx.enqueue_function[kernel](
            a_tma_op,
            b_tma_op,
            c,
            Int32(ceildiv(K, BK)),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(ceildiv(N, BN), ceildiv(M, BM)),
                block_dim=(block_dim),
                shared_mem_bytes=smem_use,
            ),
        )
