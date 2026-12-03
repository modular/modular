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
"""Dispatch entry points for SM100 (B200+) structured matmul kernels.

Selects between GEMV, split-K GEMV, small-MN GEMMs, heuristic outlier configs,
and the warp-specialized TMA/UMMA tile GEMM based on problem shape and dtype,
falling back to vendor BLAS only for untuned or low-performance shapes and for
operands that are not 16-byte aligned.
"""
from std.math import align_up, ceildiv
from std.sys import (
    get_defined_bool,
    get_defined_int,
    simd_width_of,
    size_of,
)

from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from layout import (
    DefaultEngine,
    RowMajorLayout,
    TensorEngine,
    TileTensor,
)
from std.logger import Logger

from std.utils.coord import Coord
from std.utils.index import Index
from std.collections import OptionalReg

from .....utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    GemmShape,
    identity_compute_fn,
    no_epilogue_fn,
)
from .....utils_gpu import MatmulKernels, _vendor_blas_fallback_disabled
from ..structured_kernels.config import (
    MatmulConfig,
    build_sm100_matmul_configs,
    build_sm100_batched_matmul_configs,
    choose_config,
    default_matmul_config_bf16_fp8,
    GEMMKind,
)
from ... import (
    gemm_mma_cpasync,
    gemv_gpu,
    matmul_kernel_naive,
    matmul_kernel_naive_compute_fn,
    matmul_kernel_naive_epilogue_fn,
    multistage_gemm,
)
from ....vendor.matmul import matmul as matmul_vendor
from ...tile_scheduler import RasterOrder
from linalg.gemv import (
    gemv_split_k,
    gemv_split_k_compute_fn,
    gemv_split_k_epilogue_fn,
    gemv_gpu_dispatch,
    GEMVAlgorithm,
)
from .matmul import (
    blackwell_matmul_tma_umma_warp_specialized,
    blackwell_batched_matmul_tma_umma_warp_specialized,
    splitk_grid,
)
from internal_utils import Table
from .tuning_configs import (
    _get_tuning_list_sm100_fp8,
    _get_tuning_list_sm100_fp32,
    TuningConfigSM100,
    TuningConfigSmallMNGemms,
    _get_tuning_list_sm100_bf16,
    _get_tuning_list_sm100_batched_bf16,
    _get_tuning_list_sm100_batched_fp8,
    _get_tuning_list_sm100_batched_fp32,
    _get_tuning_list_small_MN_gemms_bf16,
)

comptime DISPATCH_MISS = 0
comptime DISPATCH_HIT = 1

comptime logger = Logger()


@inline(.always)
def _small_MN_gemms_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    config: TuningConfigSmallMNGemms,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor,
    b: TileTensor,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert c.rank == 2
    comptime assert a.rank == 2
    comptime assert b.rank == 2

    comptime if config.kernel_kind == GEMVAlgorithm.GemmMmaCpasync:
        var m = Int(c.dim[0]())
        comptime static_K = a.static_shape[1]
        comptime static_N = c.static_shape[1]
        comptime if has_epilogue_fn:
            gemm_mma_cpasync[
                pdl_level=pdl_level,
                tile_k=config.tile_k,
                swapAB=config.swapAB,
            ](c, a, b, m, static_K, static_N, 1, epilogue_fn, ctx)
        elif has_compute_fn:
            gemm_mma_cpasync[
                pdl_level=pdl_level,
                tile_k=config.tile_k,
                swapAB=config.swapAB,
            ](c, a, b, m, static_K, static_N, 1, compute_fn, ctx)
        else:
            gemm_mma_cpasync[
                pdl_level=pdl_level,
                tile_k=config.tile_k,
                swapAB=config.swapAB,
            ](c, a, b, m, static_K, static_N, 1, ctx)
    else:
        comptime c_type = c.dtype
        comptime a_type = a.dtype
        comptime b_type = b.dtype
        comptime simd_width = simd_width_of[a_type, target=ctx.target]()
        comptime static_N = c.static_shape[1]
        # m is only known at runtime, so the grid can overshoot the final
        # rows whenever tile_m > 1 (m % tile_m != 0); the row guard must
        # then be on. The column guard is comptime-decidable from static N.
        comptime check_bounds_m = config.tile_m > 1
        comptime check_bounds_n = static_N % config.tile_n != 0

        var m = Int(c.dim[0]())
        var n = Int(c.dim[1]())
        var k = Int(a.dim[1]())

        comptime c_layout = type_of(c).LayoutType
        comptime a_layout = type_of(a).LayoutType
        comptime b_layout = type_of(b).LayoutType

        comptime if has_epilogue_fn:
            comptime kernel = gemv_split_k_epilogue_fn[
                c_type,
                a_type,
                b_type,
                c_layout,
                a_layout,
                b_layout,
                type_of(c).Engine,
                type_of(a).Engine,
                type_of(b).Engine,
                EpilogueFnType,
                simd_width=simd_width,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                num_threads=config.num_threads,
                unroll_factor=config.unroll_factor,
                check_bounds_m=check_bounds_m,
                check_bounds_n=check_bounds_n,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a.as_imm(),
                b.as_imm(),
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=GridBlockAttributeLaunchConfig(
                    grid_dim=(
                        ceildiv(m, config.tile_m),
                        ceildiv(n, config.tile_n),
                    ),
                    block_dim=config.num_threads,
                    attributes=pdl_launch_attributes(pdl_level),
                ),
                host_args=(epilogue_fn,),
            )
        elif has_compute_fn:
            comptime kernel = gemv_split_k_compute_fn[
                c_type,
                a_type,
                b_type,
                c_layout,
                a_layout,
                b_layout,
                type_of(c).Engine,
                type_of(a).Engine,
                type_of(b).Engine,
                ComputeFnType,
                simd_width=simd_width,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                num_threads=config.num_threads,
                unroll_factor=config.unroll_factor,
                check_bounds_m=check_bounds_m,
                check_bounds_n=check_bounds_n,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a.as_imm(),
                b.as_imm(),
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=GridBlockAttributeLaunchConfig(
                    grid_dim=(
                        ceildiv(m, config.tile_m),
                        ceildiv(n, config.tile_n),
                    ),
                    block_dim=config.num_threads,
                    attributes=pdl_launch_attributes(pdl_level),
                ),
                host_args=(compute_fn,),
            )
        else:
            comptime kernel = gemv_split_k[
                c_type,
                a_type,
                b_type,
                c_layout,
                a_layout,
                b_layout,
                type_of(c).Engine,
                type_of(a).Engine,
                type_of(b).Engine,
                simd_width=simd_width,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                num_threads=config.num_threads,
                unroll_factor=config.unroll_factor,
                check_bounds_m=check_bounds_m,
                check_bounds_n=check_bounds_n,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a.as_imm(),
                b.as_imm(),
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=GridBlockAttributeLaunchConfig(
                    grid_dim=(
                        ceildiv(m, config.tile_m),
                        ceildiv(n, config.tile_n),
                    ),
                    block_dim=config.num_threads,
                    attributes=pdl_launch_attributes(pdl_level),
                ),
            )


@inline(.always)
def dispatch_gemv[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = True,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Dispatch M=1 (or N=1) matmul to GEMV or SM100 GEMM based on (N, K).

    For most M=1 shapes GEMV is preferred, but for certain large (N, K)
    combinations the SM100 GEMM kernel achieves higher throughput. Add new
    (N, K) pairs to `SM100_GEMV_SHAPES` as they are identified through benchmarking.

    N=1 always routes to GEMV: SM100 TMA requires N * sizeof(c_type) % 16 == 0.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        EpilogueFnType: Type of the elementwise epilogue closure
            (inferred).
        ComputeFnType: Type of the compute epilogue closure (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `False`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
        has_epilogue_fn: Whether `epilogue_fn` stores the output
            (defaults to `False`).
        has_compute_fn: Whether to apply `compute_fn` (defaults to
            `True`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        epilogue_fn: Stores each output value. Ignored unless
            `has_epilogue_fn`.
        compute_fn: Compute epilogue, for example a static scale, applied
            to each output value before it is stored. Ignored unless
            `has_compute_fn`.
        ctx: Device context used to enqueue the selected kernel.
    """
    comptime static_N = c.static_shape[1]
    comptime static_K = a.static_shape[1]

    comptime static_NK = Index(static_N, static_K)

    # (N, K) shapes where SM100 GEMM outperforms GEMV kernel.
    comptime SM100_GEMV_SHAPES = [
        Index(12288, 1536),
        Index(7168, 8192),
        Index(7168, 21504),
        Index(7168, 18432),
        Index(16384, 512),
        Index(8192, 512),
        Index(32768, 1280),
        Index(4096, 1280),
    ]

    comptime if static_NK in SM100_GEMV_SHAPES:
        var status = sm100_heuristic_and_outliers_dispatch[
            transpose_b=transpose_b,
            pdl_level=pdl_level,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, epilogue_fn, compute_fn, ctx)

        if status:
            logger.info("------ Executing SM100 GEMV kernel ------")
            return

    logger.info("------ Executing GEMV Matmul------")
    comptime if has_epilogue_fn:
        gemv_gpu[transpose_b=transpose_b, pdl_level=pdl_level](
            c, a, b, epilogue_fn, ctx
        )
    elif has_compute_fn:
        gemv_gpu[transpose_b=transpose_b, pdl_level=pdl_level](
            c, a, b, compute_fn, ctx
        )
    else:
        gemv_gpu[
            transpose_b=transpose_b,
            pdl_level=pdl_level,
        ](c, a, b, ctx)


@inline(.always)
def matmul_dispatch_sm100[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    row_invariant: Bool = False,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    ctx: DeviceContext,
) raises:
    """Dispatches a 2D matmul to the appropriate SM100 (B200+) kernel.

    Same as the `compute_fn` overload without a compute epilogue.

    Parameters:
        c_type: Output element type.
        a_type: Element type of the LHS operand `a`.
        b_type: Element type of the RHS operand `b`.
        transpose_b: Whether `b` is stored transposed (defaults to
            `False`).
        use_tf32: Whether to allow TF32 (truncated mantissa) multiplies
            for float32 instead of requiring IEEE-fp32 precision
            (defaults to `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel()`).
        row_invariant: Whether a one-row BF16 matmul with `transpose_b`
            stays off the GEMV and takes the multi-row dispatch, which
            makes a one-row launch and a multi-row one agree wherever the
            heuristic picks the same kernel and split count (defaults to
            `False`). It pins no configuration: `m` still selects the
            tuning-table bucket, so rows either side of a bucket edge
            reduce K in a different order.
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        ctx: Device context used to enqueue the selected kernel.
    """
    _matmul_dispatch_sm100_impl[
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=False,
        has_compute_fn=False,
        row_invariant=row_invariant,
    ](c, a, b, no_epilogue_fn, identity_compute_fn, ctx)


@inline(.always)
def matmul_dispatch_sm100[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_compute_fn: Bool = True,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Dispatches a 2D matmul with a compute epilogue closure to the
    appropriate SM100 (B200+) kernel.

    Routes the problem to GEMV for M=1 or N=1 shapes, to the IEEE-fp32 split-K
    GEMV for precise float32, or to the dtype-specific SM100 dispatcher (bf16,
    fp8, fp32) for general shapes, falling back to vendor BLAS when no Mojo
    SM100 config applies or an operand is not 16-byte aligned. In autotuning
    mode, launches a single compile-time-configured kernel from environment
    defines.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        ComputeFnType: Type of the compute epilogue closure (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `False`).
        use_tf32: Whether to allow TF32 (truncated mantissa) multiplies
            for float32 instead of requiring IEEE-fp32 precision
            (defaults to `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
        has_compute_fn: Whether to apply `compute_fn`. When False,
            `compute_fn` is ignored (defaults to `True`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        compute_fn: Compute epilogue, for example a static scale, applied
            to each output value before it is stored. Signature:
            `def[dtype, width, *, alignment](Coord, SIMD) -> SIMD`.
        ctx: Device context used to enqueue the selected kernel.
    """
    _matmul_dispatch_sm100_impl[
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=False,
        has_compute_fn=has_compute_fn,
    ](c, a, b, no_epilogue_fn, compute_fn, ctx)


@inline(.always)
def matmul_dispatch_sm100[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Dispatches a 2D matmul that stores its output through an elementwise
    epilogue closure to the appropriate SM100 (B200+) kernel.

    Routes like the `compute_fn` overload. `c` supplies the output shape;
    `epilogue_fn` stores each output value, so the kernels do not write `c`
    except on the vendor BLAS path, which runs the matmul into `c` before
    handing each output to `epilogue_fn`.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        EpilogueFnType: Type of the elementwise epilogue closure
            (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `False`).
        use_tf32: Whether to allow TF32 (truncated mantissa) multiplies
            for float32 instead of requiring IEEE-fp32 precision
            (defaults to `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        epilogue_fn: Stores each output value. Signature:
            `def[dtype, width, *, alignment](Coord, SIMD)`.
        ctx: Device context used to enqueue the selected kernel.
    """
    _matmul_dispatch_sm100_impl[
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=True,
        has_compute_fn=False,
    ](c, a, b, epilogue_fn, identity_compute_fn, ctx)


@inline(.always)
def _matmul_dispatch_sm100_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    use_tf32: Bool,
    pdl_level: PDLLevel,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    row_invariant: Bool = False,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Shared body of the `matmul_dispatch_sm100` overloads.

    `epilogue_fn` stores the output when `has_epilogue_fn` is set, and
    `compute_fn` is applied before the store when `has_compute_fn` is set;
    each is ignored otherwise. `row_invariant` keeps a one-row launch off
    the GEMV and does nothing else; see the plain `matmul_dispatch_sm100`
    overload for what that does and does not promise.
    """
    comptime assert not row_invariant or (
        a_type == .bfloat16 and c_type == .bfloat16 and transpose_b
    ), "row_invariant covers BF16 matmuls with transpose_b only"
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    comptime assert a_type == b_type, "a_type and b_type must be the same"
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "pass either epilogue_fn or compute_fn, not both"

    var m = Int(c.dim[0]())
    comptime static_N = c.static_shape[1]
    comptime static_K = a.static_shape[1]

    # When N is dynamic, static_N will be set to -1.
    comptime has_static_N = static_N > -1

    comptime if get_defined_bool["AUTOTUNING_MODE", False]():
        comptime BM = get_defined_int["TUNE_BM", 128]()
        comptime BN = get_defined_int["TUNE_BN", 64]()
        comptime BK = (
            TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]()
        )
        comptime MMA_K = 32 // size_of[a_type]()
        comptime CLUSTER_DIM_X = get_defined_int["TUNE_CLUSTER_DIM_X", 2]()
        comptime CLUSTER_DIM_Y = get_defined_int["TUNE_CLUSTER_DIM_Y", 1]()
        comptime CLUSTER_DIM_Z = get_defined_int["TUNE_CLUSTER_DIM_Z", 1]()
        comptime CLUSTER_DIM = (CLUSTER_DIM_X, CLUSTER_DIM_Y, CLUSTER_DIM_Z)
        comptime BLOCK_SWIZZLE_SIZE = get_defined_int[
            "TUNE_BLOCK_SWIZZLE_SIZE", 0
        ]()
        comptime RASTERIZE_ORDER = get_defined_int["TUNE_RASTER_ORDER", 1]()
        comptime CTA_GROUP = get_defined_int["TUNE_CTA_GROUP", 2]()
        comptime K_GROUP_SIZE = get_defined_int["TUNE_K_GROUP_SIZE", 1]()
        comptime AB_SWAPPED = get_defined_bool["TUNE_AB_SWAPPED", False]()
        comptime NUM_SPLIT_K = get_defined_int["TUNE_NUM_SPLIT_K", 1]()
        comptime STAGES = get_defined_int["TUNE_STAGES", 0]()
        comptime NUM_ACCUM = get_defined_int["TUNE_NUM_ACCUM", 2]()
        comptime NUM_CLC = get_defined_int["TUNE_NUM_CLC", 2]()

        comptime umma_shape = (BM * CTA_GROUP, BN * CTA_GROUP, MMA_K)

        comptime config = MatmulConfig[a_type, b_type, c_type, transpose_b](
            mma_shape=(
                Int(umma_shape[0]),
                Int(umma_shape[1]),
                Int(umma_shape[2]),
            ),
            cluster_shape=CLUSTER_DIM,
            block_swizzle_size=BLOCK_SWIZZLE_SIZE,
            raster_order=RasterOrder(Int32(RASTERIZE_ORDER)),
            cta_group=CTA_GROUP,
            AB_swapped=AB_SWAPPED,
            k_group_size=K_GROUP_SIZE,
            use_tma_epilogue_load=False,
            num_split_k=NUM_SPLIT_K,
            num_pipeline_stages=Optional[Int](STAGES) if STAGES > 0 else None,
            num_accum_pipeline_stages=NUM_ACCUM,
            num_clc_pipeline_stages=NUM_CLC,
        )

        comptime PROFILE_TILES = get_defined_int["TUNE_PROFILE_TILES", 0]()
        return blackwell_matmul_tma_umma_warp_specialized[
            transpose_b=transpose_b,
            config=config,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=Optional[UInt32](
                UInt32(PROFILE_TILES)
            ) if PROFILE_TILES
            > 0 else None,
        ](c, a, b, ctx)

    # The GEMVs and TMA need 16-byte-aligned operands, and a graph can pass one
    # that starts inside a larger buffer, such as one row of a column slice.
    # Vendor BLAS takes any address, but it rounds fp32 to TF32 and its compute
    # pass needs an aligned `c`, so those cases keep the paths below.
    comptime if use_tf32 or a_type != .float32:
        var c_aligned = Int(c.unsafe_ptr()) % 16 == 0
        if (
            Int(a.unsafe_ptr()) % 16 != 0
            or Int(b.unsafe_ptr()) % 16 != 0
            or not c_aligned
        ) and (c_aligned or not has_compute_fn):
            return _vendor_blas_matmul_sm100[
                transpose_b=transpose_b,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

    # M = 1 (or N = 1): dispatch to the GEMV, which routes the (N, K) shapes
    # in `SM100_GEMV_SHAPES` back to the SM100 GEMM.
    comptime if a_type in (DType.bfloat16, DType.float8_e4m3fn):
        # A row-invariant launch takes the multi-row path below at M = 1 as
        # well: the GEMV reduces K in another order, so a speculative verify's
        # row would differ from the decode step's. N = 1 still takes the GEMV.
        if static_N == 1 or (m == 1 and not row_invariant):
            dispatch_gemv[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)
            return

    # Tiny-/mid-M, small-N FP32 GEMM (e.g. the decode router/gate GEMM:
    # M<=64, N=128, K=6144, transpose_b). The SM100 tile GEMM launches only
    # ~2 CTAs for tiny M, leaving HBM and the MMA units almost idle; the
    # split-K GEMV (warps along K, all-K-in-block) instead streams the N*K
    # weight across many CTAs.
    #
    # M-adaptive tile_m: each GEMV block processes tile_m output rows, reusing
    # the weight tile across them. This cuts the redundant L2 weight re-reads
    # (~ceildiv(M, tile_m) * N*K) at the cost of a larger per-thread
    # [tile_m, tile_n] accumulator and warp-reduce tail, so the optimum is
    # M-dependent and non-monotone (grid quantization). The bucket boundaries
    # below are the swept winners on B200; crossover to the tile GEMM is
    # max(64, min(256, 8192 // N)) rows: 64 at N=128 (its tensor-core weight
    # reuse wins for larger M), later for a narrower N, which leaves the tile
    # GEMM a CTA or two. KERN-3076.
    #
    # Gate is conservative so FP32 shapes the tile GEMM serves better are not
    # diverted: static_N<=256 (weight dominates; wider N favors MMA) and
    # static_K>=2048 (enough K to hide the many-CTA launch). A fused epilogue
    # is applied per output element by the GEMV.
    comptime has_precise_f32_gemv = (
        a_type == .float32
        and c_type == .float32
        and transpose_b
        and has_static_N
        and static_N <= 256
        and static_K >= 2048
        and static_K % simd_width_of[a_type, target=ctx.target]() == 0
    )

    # use_tf32=False promises IEEE-fp32 multiplies, which the SM100 tensor
    # core cannot deliver (tcgen05 has no fp32 UMMA kind) — the split-K GEMV
    # is the only fp32-precise path, so the shape must satisfy its gate.
    comptime assert use_tf32 or a_type != .float32 or has_precise_f32_gemv, (
        "use_tf32=False requires the IEEE-fp32 split-K GEMV: an fp32"
        " transpose_b matmul with static N <= 256 and static K >= 2048 (K a"
        " multiple of the fp32 simd width); this shape has no fp32-precise"
        " SM100 path"
    )

    comptime if has_precise_f32_gemv:
        comptime gemv_max_m = max(64, min(256, 8192 // static_N))

        # tile_m is a comptime kernel param, so each bucket instantiates a
        # distinct gemv_split_k; the runtime `m` selects the bucket.
        def _dispatch_split_k[tile_m: Int]() raises {imm}:
            _dispatch_gemv_split_k[
                transpose_b=transpose_b,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                tile_m=tile_m,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

        if m <= 6:
            _dispatch_split_k[1]()
            return
        elif m <= 12:
            _dispatch_split_k[2]()
            return
        # Past gemv_max_m the UMMA tile GEMM takes over, which truncates fp32
        # operands to TF32's 10-bit mantissa (accumulation stays fp32).
        # use_tf32=False keeps every M on this IEEE-fp32 GEMV instead
        # (KERN-3151), giving up tensor-core weight reuse at large M.
        elif m <= gemv_max_m or not use_tf32:
            _dispatch_split_k[4]()
            return

    # C's row stride is not 16-byte aligned, so no TMA descriptor can
    # describe C.
    comptime has_unaligned_n_alt_dispatch = (
        a_type in (DType.bfloat16, DType.float8_e4m3fn)
        and c_type == .bfloat16
        and transpose_b
        and has_static_N
        and static_N * size_of[c_type]() % 16 != 0
    )

    comptime if has_unaligned_n_alt_dispatch:
        comptime has_split_k_band = (
            static_N <= 642
            and static_K >= 128
            and static_K % simd_width_of[a_type, target=ctx.target]() == 0
        )

        comptime if has_split_k_band:

            def _dispatch_unaligned_n_split_k[tile_m: Int]() raises {imm}:
                logger.info(
                    (
                        "------ Dispatching to SM100 unaligned-N split-K GEMV"
                        " (tile_m="
                    ),
                    tile_m,
                    ") ------ Problem Shape: MNK=[",
                    m,
                    ", ",
                    static_N,
                    ", ",
                    static_K,
                    "]",
                )
                _dispatch_gemv_split_k[
                    transpose_b=transpose_b,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    pdl_level=pdl_level,
                    tile_m=tile_m,
                ](c, a, b, epilogue_fn, compute_fn, ctx)

            if m <= 6:
                _dispatch_unaligned_n_split_k[1]()
                return
            elif m <= 12:
                _dispatch_unaligned_n_split_k[2]()
                return
            elif m <= 64:
                _dispatch_unaligned_n_split_k[4]()
                return

    comptime if _vendor_blas_fallback_disabled():
        comptime if (
            (
                (
                    a_type == .bfloat16
                    and c_type in (DType.bfloat16, DType.float8_e4m3fn)
                )
                or (a_type == .float8_e4m3fn and c_type in (DType.bfloat16,))
                or (a_type == .float32 and c_type in (DType.float32,))
            )
            and static_N * size_of[c_type]() % 16 == 0
            and static_K * size_of[a_type]() % 16 == 0
            and transpose_b
        ):
            var status = sm100_heuristic_and_outliers_dispatch[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)
            if status:
                return
            else:
                raise Error(
                    "Heuristic failed to find a config for this (N,K) or m"
                )

    var epilogue_type = String("None")

    comptime if has_epilogue_fn:
        epilogue_type = String("Elementwise Epilogue Value")
    elif has_compute_fn:
        epilogue_type = String("Compute Epilogue")

    logger.info("------ Dispatching to SM100 (B200+) ------")
    logger.info(
        "Input Data Types: ",
        a_type,
        ", ",
        b_type,
        " Output Data Type: ",
        c_type,
        " Problem Shape: MNK=[",
        m,
        ", ",
        static_N,
        ", ",
        static_K,
        "]",
        " Epilogue Type: ",
        epilogue_type,
    )

    # Default matmul config for SM100.
    comptime MMA_K = 32 // size_of[a_type]()
    comptime BK = (TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]())

    # SM100 kernel requirements:
    # 1. `N * size_of(c_type) % 16B == 0` for output buffer (TMA requirement).
    # 2. Supported output dtypes: bfloat16, float8_e4m3fn, and float32.
    #    float32 input only supports float32 output.
    #    float8_e4m3fn input only supports bfloat16 output.
    comptime if (
        static_N * size_of[c_type]() % 16 == 0
        and static_K * size_of[a_type]() % 16 == 0
        and transpose_b
    ):
        var status = DISPATCH_MISS

        comptime if a_type == .bfloat16 and c_type in (
            DType.bfloat16,
            DType.float8_e4m3fn,
        ):
            status = matmul_dispatch_sm100_bf16[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

        elif a_type == .float8_e4m3fn and c_type in (DType.bfloat16,):
            status = matmul_dispatch_sm100_fp8[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

        elif a_type == .float32 and c_type in (DType.float32,):
            status = matmul_dispatch_sm100_fp32[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

        elif a_type == .bfloat16 and c_type in (DType.float32,):
            # The heuristic configs are not tuned for fp32 output, so only
            # shapes a tuned row covers leave vendor BLAS.
            status = sm100_heuristic_and_outliers_dispatch[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                outliers_only=True,
            ](c, a, b, epilogue_fn, compute_fn, ctx)

        if status:
            logger.info("------ Executing MOJO SM100 Matmul------")
            return

    # Fallback to vendor matmul for untuned shapes.
    # We assume this is always a hit because the worst case is a naive matmul.
    return _vendor_blas_matmul_sm100[
        transpose_b=transpose_b,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)


@inline(.always)
def _dispatch_gemv_split_k[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
    tile_m: Int,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor,
    b: TileTensor,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime if has_epilogue_fn:
        gemv_gpu_dispatch[
            transpose_b=transpose_b, pdl_level=pdl_level, tile_m=tile_m
        ](GEMVAlgorithm.GemvSplitK, c, a, b, epilogue_fn, ctx)
    elif has_compute_fn:
        gemv_gpu_dispatch[
            transpose_b=transpose_b, pdl_level=pdl_level, tile_m=tile_m
        ](GEMVAlgorithm.GemvSplitK, c, a, b, compute_fn, ctx)
    else:
        gemv_gpu_dispatch[
            transpose_b=transpose_b,
            pdl_level=pdl_level,
            tile_m=tile_m,
        ](GEMVAlgorithm.GemvSplitK, c, a, b, ctx)


@inline(.always)
# NOTE:
# 1. SM100 matmul supports compute lambdas, so we should use normal and
#    compute lambdas.
def matmul_dispatch_sm100_fp8[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = True,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises -> Int:
    """Dispatches an FP8-input SM100 matmul to a tuned or heuristic config.

    For M <= 128, tries the heuristic outlier dispatch first and falls back to
    the default SM100 config on a miss. For larger M, searches the FP8 tuning
    table by static M bucket, then falls through to the heuristic outlier
    dispatch for untuned (N, K) shapes. Only bfloat16 output is supported.
    `epilogue_fn` stores each output value when `has_epilogue_fn` is set,
    and `compute_fn` is applied to each output value when `has_compute_fn`
    is set; each is ignored otherwise.
    """
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    comptime static_N = c.static_shape[1]
    comptime static_K = a.static_shape[1]

    comptime assert c_type in (DType.bfloat16,), "Only support bfloat16 output"

    comptime MMA_K = 32
    comptime BK = (TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]())
    var m = Int(c.dim[0]())

    if m <= 128:
        var status = sm100_heuristic_and_outliers_dispatch[
            transpose_b=transpose_b,
            pdl_level=pdl_level,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, epilogue_fn, compute_fn, ctx)
        if status:
            return status

        # Untuned small-M (N, K): unlike the fp8-OUTPUT case,
        # `select_and_launch_sm100_config` has no never-miss for bf16 output, so
        # it DISPATCH_MISSes when `choose_config` yields a config absent from the
        # sampled config set. That happens for the small-M decode band
        # (Nemotron c=32, m in {25..31}: `choose_config` picks mma_n=16/cta=1,
        # which no build_sm100_matmul_configs grid sample -- stepped by 8, with m
        # passed exact -- ever produces), which would fall back to vendor
        # cuBLASLt. Mirror the fp8-output never-miss above: launch the guaranteed
        # -valid default SM100 config on MAX's own tcgen05 Mojo FP8 kernel. The
        # static-scale compute epilogue rides through as `compute_fn`.
        comptime default_config = default_matmul_config_bf16_fp8[
            a_type, b_type, c_type, transpose_b
        ]()
        _blackwell_matmul_with_epilogues[
            transpose_b,
            config=default_config,
            pdl_level=pdl_level,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, epilogue_fn, compute_fn, ctx)
        return DISPATCH_HIT

    @inline(.nodebug)
    def _dispatch[entry: TuningConfigSM100]() raises {imm}:
        comptime config = MatmulConfig[a_type, b_type, c_type, transpose_b](
            mma_shape=entry.mma_shape,
            cluster_shape=entry.cluster_shape,
            block_swizzle_size=entry.block_swizzle_size,
        )

        return _blackwell_matmul_with_epilogues[
            transpose_b,
            config=config,
            pdl_level=pdl_level,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, epilogue_fn, compute_fn, ctx)

    @inline(.nodebug)
    def _search[
        T: Table[TuningConfigSM100],
        domain: List[Int] = List[Int](),
    ]() raises {imm} -> Int:
        comptime m_values = T.query_values[Int, domain=domain](
            rule=lambda (x: TuningConfigSM100) -> Int: x.M
        )

        comptime for static_m in m_values:
            if m <= static_m:
                comptime idx_list = T.query_index[domain=domain](
                    rule=lambda (x: TuningConfigSM100) -> Bool: x.M == static_m
                )

                comptime if idx_list:
                    comptime entry = T.configs[idx_list[0]]
                    _dispatch[entry]()
                    return DISPATCH_HIT
                else:
                    # Dynamic m is in range but no corresponding config exists
                    # in the table.
                    break

        return DISPATCH_MISS

    comptime tuning_list = _get_tuning_list_sm100_fp8[mma_k=MMA_K, bk=BK]()
    comptime tuning_table = Table(tuning_list, "tuning_table_sm100_fp8")

    comptime nk_idx_list = tuning_table.query_index(
        rule=lambda (x: TuningConfigSM100) -> Bool: x.K == static_K
        and x.N == static_N
    )

    # TODO: Re-enable the following tuning dispatch.
    # Make sure `domain(nk_idx_list)` is not empty.
    if m > 128:
        comptime if nk_idx_list:
            if _search[tuning_table, domain=nk_idx_list]() == DISPATCH_HIT:
                return DISPATCH_HIT

    # TODO(KERN-2084): Enable default matmul for large shapes to increase
    # accuracy.

    # Untuned (N, K): fall through to the existing heuristic config-set
    # dispatch (the same tail the bf16 dispatcher uses at
    # `matmul_dispatch_sm100_bf16`) instead of DISPATCH_MISSing to vendor
    # cuBLASLt. `choose_config` + `build_sm100_matmul_configs` cover every
    # prefill m on MAX's own tcgen05 Mojo FP8 kernel (verified host-side:
    # 0 miss over m in [129, 8192] for the served FP8 (N, K) shapes), so this
    # keeps FP8 prefill on the Mojo kernel rather than the closed vendor BLAS.
    # The static-scale compute epilogue rides through as `compute_fn`.
    return sm100_heuristic_and_outliers_dispatch[
        transpose_b=transpose_b,
        pdl_level=pdl_level,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)


def _sm100_outlier_configs[
    a_type: DType, mma_k: Int, bk: Int, static_N: Int, static_K: Int
]() -> List[TuningConfigSM100]:
    """Per-dtype heuristic outlier tuning list, filtered to this (N, K).

    Uses a comptime branch (not a ternary) so the fp8 list -- which bakes
    `mma_k` into its tile shapes -- is never instantiated for bf16/fp32.
    """

    @inline(.always)
    def rule(x: TuningConfigSM100) {} -> Bool:
        return x.K == static_K and x.N == static_N

    comptime if a_type == .bfloat16:
        return Table(
            _get_tuning_list_sm100_bf16(), "bf16_heuristic_outliers"
        ).find(rule=rule)
    elif a_type == .float32:
        return Table(
            _get_tuning_list_sm100_fp32(), "fp32_heuristic_outliers"
        ).find(rule=rule)
    else:
        return Table(
            _get_tuning_list_sm100_fp8[mma_k, bk](), "fp8_heuristic_outliers"
        ).find(rule=rule)


@inline(.always)
def _outlier_fits_device[
    tuning_config: TuningConfigSM100
](ctx: DeviceContext, m: Int, n: Int) raises -> Bool:
    """Returns whether the device can hold every CTA of a split-K row's grid.

    The splits of a tile wait on each other, so the split-K launcher needs
    the whole grid resident; a device with fewer SMs (a smaller part or a
    MIG slice) falls through to the next row or the heuristic instead.

    Parameters:
        tuning_config: The outlier row.

    Args:
        ctx: Device context of the launch.
        m: Rows of the output.
        n: Columns of the output.

    Returns:
        True for rows without split-K or whose grid fits.
    """
    comptime if tuning_config.num_split_k == 1:
        return True
    var grid = splitk_grid(
        n if tuning_config.swapAB else m,
        m if tuning_config.swapAB else n,
        tuning_config.mma_shape[0] // tuning_config.cta_group,
        tuning_config.mma_shape[1],
        tuning_config.cluster_shape[0],
        tuning_config.cluster_shape[1],
        tuning_config.num_split_k,
    )
    return grid[0] * grid[1] * grid[2] <= ctx.device().multiprocessor_count()


def _with_weight_prefetch[
    a_type: DType, b_type: DType, c_type: DType, transpose_b: Bool
](config: MatmulConfig[a_type, b_type, c_type, transpose_b]) -> MatmulConfig[
    a_type, b_type, c_type, transpose_b
]:
    """Returns `config` with the producer prefetching weight tiles.

    Same depth rule as `choose_config`: at most 4 k-groups, capped by the
    ring, so a deeper prefetch cannot fill it before any barrier fires.
    """
    var prefetch_config = config
    prefetch_config.prefetch_tiles_n = min(
        4, config.num_pipeline_stages // config.k_group_size
    )
    return prefetch_config


def select_and_launch_sm100_config[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    # Declared before `launch_type` so the callback signature can reference it;
    # inferred from the `epilogue_tensor` argument, defaulting when it is None.
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    launch_type: def[config: MatmulConfig[...]](
        TileTensor[mut=True, c_type, ...],
        TileTensor[a_type, ...],
        TileTensor[b_type, ...],
        DeviceContext,
        OptionalReg[
            TileTensor[
                c_type,
                RowMajorLayout[Int64, Int64],
                ImmAnyOrigin,
                Engine=EpilogueEngine,
            ]
        ],
    ) raises -> None,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_tensor: Bool = False,
    epilogue_is_1d: Bool = False,
    has_compute_fn: Bool = True,
    has_epilogue_fn: Bool = False,
    outliers_only: Bool = False,
](
    launch: launch_type,
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            c_type,
            RowMajorLayout[Int64, Int64],
            ImmAnyOrigin,
            Engine=EpilogueEngine,
        ]
    ] = None,
) raises -> Int:
    """Selects and launches an SM100 matmul config for the given shape.

    Checks the per-dtype outlier tuning list for a matching (N, K, M) config,
    then falls back to the heuristic config set from `build_sm100_matmul_configs`
    chosen via `choose_config`. For float8_e4m3fn output, always launches the
    default config on a miss; other dtypes return `DISPATCH_MISS`. With
    `outliers_only`, a shape no outlier row covers returns `DISPATCH_MISS`
    without trying the heuristic.
    """
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    var m = Int(c.dim[0]())
    comptime static_N = c.static_shape[1]
    comptime static_K = a.static_shape[1]

    comptime assert a_type == b_type and a_type in (
        DType.bfloat16,
        DType.float8_e4m3fn,
        DType.float32,
    ), "Only support bfloat16, float8_e4m3fn, and float32 input types"
    comptime assert (
        a_type != .float32 or c_type == .float32
    ), "float32 input only supports float32 output"

    comptime MMA_K = 32 // size_of[a_type]()
    comptime BK = (TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]())

    comptime outlier_configs = _sm100_outlier_configs[
        a_type, MMA_K, BK, static_N, static_K
    ]()

    # do not use outliers list when c_type is FP8 as we don't support all tile shapes dude to TMA requirements
    comptime if c_type != .float8_e4m3fn:
        # Split-K writes the reduced sums itself and cannot apply an
        # epilogue, so instantiations that carry one skip split-K rows and
        # fall through to the heuristic.
        comptime split_k_allowed = (
            not has_compute_fn
            and not has_epilogue_fn
            and not has_epilogue_tensor
        )
        # Only the split-K reduction writes fp32 from narrower inputs.
        comptime split_k_only = c_type == .float32 and a_type != .float32
        comptime for tuning_config in outlier_configs:
            comptime if (
                tuning_config.num_split_k == 1 and not split_k_only
            ) or (tuning_config.num_split_k > 1 and split_k_allowed):
                if (
                    m >= tuning_config.M
                    and m < tuning_config.M_end
                    and _outlier_fits_device[tuning_config](ctx, m, static_N)
                ):
                    comptime row_config = MatmulConfig[
                        a_type, b_type, c_type, transpose_b
                    ](
                        mma_shape=tuning_config.mma_shape,
                        cta_group=tuning_config.cta_group,
                        cluster_shape=tuning_config.cluster_shape,
                        block_swizzle_size=tuning_config.block_swizzle_size,
                        raster_order=tuning_config.rasterize_order,
                        AB_swapped=tuning_config.swapAB,
                        num_pipeline_stages=Optional[Int](
                            tuning_config.num_pipeline_stages
                        ) if tuning_config.num_pipeline_stages
                        > 0 else None,
                        num_accum_pipeline_stages=tuning_config.num_accum_pipeline_stages,
                        num_clc_pipeline_stages=tuning_config.num_clc_pipeline_stages,
                        k_group_size=tuning_config.k_group_size,
                        num_split_k=tuning_config.num_split_k,
                        use_tma_epilogue_load=has_epilogue_tensor,
                        epilogue_is_1d=epilogue_is_1d,
                    )
                    comptime matmul_config = _with_weight_prefetch(
                        row_config
                    ) if tuning_config.weight_prefetch else row_config
                    comptime assert (
                        not tuning_config.weight_prefetch
                        or matmul_config.prefetch_tiles_n > 0
                    ), "a weight_prefetch row resolves to no prefetch"

                    logger.info(
                        "dispatching to outlier config: ", matmul_config
                    )

                    launch[matmul_config](c, a, b, ctx, epilogue_tensor)
                    return DISPATCH_HIT

    comptime if outliers_only:
        return DISPATCH_MISS

    comptime configs = build_sm100_matmul_configs[
        a_type,
        b_type,
        c_type,
        static_N,
        static_K,
        transpose_b,
        has_epilogue_tensor=has_epilogue_tensor,
        epilogue_is_1d=epilogue_is_1d,
    ]()
    var aligned_m = align_up(m, 64) if m >= 256 else m
    var config_runtime = choose_config[
        a_type,
        b_type,
        c_type,
        transpose_b,
        has_epilogue_tensor=has_epilogue_tensor,
        epilogue_is_1d=epilogue_is_1d,
    ](aligned_m, static_N, static_K, 1)

    comptime for config in configs:
        if config_runtime == config:
            logger.info("dispatching to config: ", config)

            launch[config](c, a, b, ctx, epilogue_tensor)
            return DISPATCH_HIT

    # For float8_e4m3fn output, dispatch should never fail; use the
    # default config.
    comptime if c_type == .float8_e4m3fn:
        comptime default_config = default_matmul_config_bf16_fp8[
            a_type,
            b_type,
            c_type,
            transpose_b,
            has_epilogue_tensor=has_epilogue_tensor,
        ]()
        launch[default_config](c, a, b, ctx, epilogue_tensor)
        return DISPATCH_HIT

    return DISPATCH_MISS


# NOTE:
# 1. SM100 matmul supports compute lambdas, so we should use normal and
#    compute lambdas.
def matmul_dispatch_sm100_bf16[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = True,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises -> Int:
    """Dispatches a bfloat16-input SM100 matmul with a compute epilogue
    closure to a tuned or heuristic config.

    Tries the small-MN GEMM tuning table for matched (N, K), then falls back
    to the heuristic outlier dispatch and finally the default SM100 config on
    a miss.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        EpilogueFnType: Type of the elementwise epilogue closure
            (inferred).
        ComputeFnType: Type of the compute epilogue closure (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
        has_epilogue_fn: Whether `epilogue_fn` stores the output
            (defaults to `False`).
        has_compute_fn: Whether to apply `compute_fn` (defaults to
            `True`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        epilogue_fn: Stores each output value. Ignored unless
            `has_epilogue_fn`.
        compute_fn: Compute epilogue, for example a static scale, applied
            to each output value before it is stored. Ignored unless
            `has_compute_fn`.
        ctx: Device context used to enqueue the selected kernel.

    Returns:
        `DISPATCH_HIT` when a kernel was launched, `DISPATCH_MISS` otherwise.
    """
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"

    comptime static_N = c.static_shape[1]
    comptime static_K = a.static_shape[1]

    comptime MMA_K = 16
    comptime BK = (TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]())

    comptime small_MN_gemms_table = Table(
        _get_tuning_list_small_MN_gemms_bf16(), "small_MN_gemms_configs"
    )

    comptime small_MN_gemms_configs = small_MN_gemms_table.find(
        rule=lambda (x: TuningConfigSmallMNGemms) -> Bool: x.K == static_K
        and x.N == static_N
    )

    comptime if small_MN_gemms_configs and c_type in (DType.bfloat16,):
        var m = Int(c.dim[0]())
        comptime for config in small_MN_gemms_configs:
            if m >= config.M and m < config.M_end:
                logger.info("Dispatching to small_MN_gemms: ", config)
                _small_MN_gemms_impl[
                    config=config,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    pdl_level=pdl_level,
                ](c, a, b, epilogue_fn, compute_fn, ctx)
                return DISPATCH_HIT

    var status = sm100_heuristic_and_outliers_dispatch[
        transpose_b=transpose_b,
        pdl_level=pdl_level,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)
    if status:
        return status

    # Untuned small-M (N, K): `select_and_launch_sm100_config`'s never-miss is
    # fp8-OUTPUT-only (config.mojo, `c_type == float8_e4m3fn` guard), so for
    # bf16 output it DISPATCH_MISSes when `choose_config` yields a config absent
    # from the sampled set. That happens for the small-M decode band (m in
    # {25..31}: `choose_config` picks mma_n=16/cta=1, which no
    # build_sm100_matmul_configs grid sample -- stepped by 8, with m passed
    # exact -- ever produces), which would fall back to vendor cuBLASLt. Mirror
    # the fp8-band fix in `matmul_dispatch_sm100_fp8`: launch the guaranteed
    # -valid default SM100 config on MAX's own tcgen05 Mojo kernel.
    comptime default_config = default_matmul_config_bf16_fp8[
        a_type, b_type, c_type, transpose_b
    ]()
    _blackwell_matmul_with_epilogues[
        transpose_b,
        config=default_config,
        pdl_level=pdl_level,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)
    return DISPATCH_HIT


def matmul_dispatch_sm100_fp32[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = True,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises -> Int:
    """Dispatches a float32 SM100 matmul via the heuristic outlier dispatch.

    Delegates directly to `sm100_heuristic_and_outliers_dispatch`; only float32
    input and output are supported.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        EpilogueFnType: Type of the elementwise epilogue closure
            (inferred).
        ComputeFnType: Type of the compute epilogue closure (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
        has_epilogue_fn: Whether `epilogue_fn` stores the output
            (defaults to `False`).
        has_compute_fn: Whether to apply `compute_fn` (defaults to
            `True`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        epilogue_fn: Stores each output value. Ignored unless
            `has_epilogue_fn`.
        compute_fn: Compute epilogue, for example a static scale. Ignored
            unless `has_compute_fn`.
        ctx: Device context used to enqueue the selected kernel.
    """
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    comptime assert (
        a_type == b_type == .float32 and c_type == .float32
    ), "matmul_dispatch_sm100_fp32 only supports float32 input and output"

    return sm100_heuristic_and_outliers_dispatch[
        transpose_b=transpose_b,
        pdl_level=pdl_level,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)


@inline(.always)
def _vendor_blas_matmul_sm100[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = False,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    comptime K = a.static_shape[1]

    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K

    try:
        logger.info("Executing vendor BLAS (cuBLAS/cublasLt)")
        comptime if has_epilogue_fn:
            return matmul_vendor[transpose_b=transpose_b](
                c, a, b, epilogue_fn, ctx
            )
        elif has_compute_fn:
            return matmul_vendor[transpose_b=transpose_b](
                c, a, b, compute_fn, ctx
            )
        else:
            return matmul_vendor[transpose_b=transpose_b,](c, a, b, ctx)

    except:
        # Fallback to multistage/naive GEMMs if cuBLAS fails.
        # This is a temporary workaround for KERN-1812.
        logger.warning("Vendor BLAS failed")

        comptime if not a_type.is_float8() and K * size_of[a_type]() >= 8 * 16:
            logger.info("Executing Multistage matmul kernel")
            comptime kernels = MatmulKernels[
                a_type, b_type, c_type, transpose_b
            ]()
            comptime config = kernels.ampere_256x64_4
            comptime if has_epilogue_fn:
                multistage_gemm[transpose_b=transpose_b, config=config](
                    c, a, b, epilogue_fn, ctx
                )
            elif has_compute_fn:
                multistage_gemm[transpose_b=transpose_b, config=config](
                    c, a, b, compute_fn, ctx
                )
            else:
                multistage_gemm[
                    transpose_b=transpose_b,
                    config=config,
                ](c, a, b, config, ctx)
        else:
            comptime BLOCK_DIM = 16
            logger.info("Executing Naive matmul kernel")
            var grid_dim = (ceildiv(m, BLOCK_DIM), ceildiv(n, BLOCK_DIM))

            comptime if has_epilogue_fn:
                comptime kernel = matmul_kernel_naive_epilogue_fn[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    EpilogueFnType,
                    BLOCK_DIM,
                    transpose_b,
                    c_engine=type_of(c).Engine,
                    a_engine=type_of(a).Engine,
                    b_engine=type_of(b).Engine,
                ]
                ctx.enqueue_function[kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=grid_dim,
                        block_dim=(BLOCK_DIM, BLOCK_DIM),
                    ),
                    host_args=(epilogue_fn,),
                )
            elif has_compute_fn:
                comptime kernel = matmul_kernel_naive_compute_fn[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    ComputeFnType,
                    BLOCK_DIM,
                    transpose_b,
                    c_engine=type_of(c).Engine,
                    a_engine=type_of(a).Engine,
                    b_engine=type_of(b).Engine,
                ]
                ctx.enqueue_function[kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=grid_dim,
                        block_dim=(BLOCK_DIM, BLOCK_DIM),
                    ),
                    host_args=(compute_fn,),
                )
            else:
                comptime kernel = matmul_kernel_naive[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    BLOCK_DIM,
                    transpose_b,
                    c_engine=type_of(c).Engine,
                    a_engine=type_of(a).Engine,
                    b_engine=type_of(b).Engine,
                ]
                ctx.enqueue_function[kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=grid_dim,
                        block_dim=(BLOCK_DIM, BLOCK_DIM),
                    ),
                )
        return


def _sm100_batched_outlier_configs[
    a_type: DType, static_N: Int, static_K: Int
]() -> List[TuningConfigSM100]:
    """Per-dtype batched heuristic outlier tuning list, filtered to this (N, K).

    Mirrors `_sm100_outlier_configs` for the batched matmul path so future
    hand-tuned fp32 batched configs added to `_get_tuning_list_sm100_batched_fp32`
    are picked up automatically. Uses a comptime branch (not a ternary) so each
    dtype's list is only instantiated for its own dtype.
    """

    @inline(.always)
    def rule(x: TuningConfigSM100) {} -> Bool:
        return x.K == static_K and x.N == static_N

    comptime if a_type == .bfloat16:
        return Table(
            _get_tuning_list_sm100_batched_bf16(),
            "batched_bf16_heuristic_outliers",
        ).find(rule=rule)
    elif a_type == .float32:
        return Table(
            _get_tuning_list_sm100_batched_fp32(),
            "batched_fp32_heuristic_outliers",
        ).find(rule=rule)
    else:
        return Table(
            _get_tuning_list_sm100_batched_fp8(),
            "batched_fp8_heuristic_outliers",
        ).find(rule=rule)


@inline(.always)
def dispatch_sm100_batched_matmul[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    transpose_b: Bool,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    ctx: DeviceContext,
) raises:
    """Dispatch batched matmul to SM100 kernel.

    First, try to dispatch to a batched matmul config from the tuning table. Then try to find a optimized config for the given shape.
    If not found, then dispatch to a default config.

    Parameters:
        c_type: Element type of the output tensor `c`.
        a_type: Element type of the LHS operand `a`.
        b_type: Element type of the RHS operand `b`.
        transpose_b: Whether `b` is stored transposed.
        pdl_level: Programmatic dependent launch level for the dispatched
            kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
    Args:
        c: Output batched matrix as a rank-3 mutable `TileTensor` of
            shape `[batch, M, N]`.
        a: LHS input batched matrix as a rank-3 immutable `TileTensor`
            of shape `[batch, M, K]`.
        b: RHS input batched matrix as a rank-3 immutable `TileTensor`
            of shape `[batch, K, N]`, or `[batch, N, K]` when
            `transpose_b` is set.
        ctx: Device context used to enqueue the selected kernel.
    """

    comptime MMA_K = 32 // size_of[a_type]()
    comptime BK = TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]()

    var batch_size = Int(c.dim(0))
    var m = Int(c.dim(1))
    comptime static_K = a.LayoutType._shape_types[2].static_value
    comptime static_N = c.LayoutType._shape_types[2].static_value

    comptime static_NK = Index(static_N, static_K)

    logger.info(
        "Dispatching to SM100 Batched Matmul B= ",
        batch_size,
        " M= ",
        m,
        " N= ",
        static_N,
        " K= ",
        static_K,
    )

    comptime outlier_configs = _sm100_batched_outlier_configs[
        a_type, static_N, static_K
    ]()

    comptime if c_type in (DType.bfloat16, DType.float32):
        comptime for tuning_config in outlier_configs:
            if (
                batch_size == tuning_config.batch_size
                and m >= tuning_config.M
                and m < tuning_config.M_end
            ):
                comptime matmul_config = MatmulConfig[
                    a_type, b_type, c_type, transpose_b
                ](
                    mma_shape=tuning_config.mma_shape,
                    cta_group=tuning_config.cta_group,
                    cluster_shape=tuning_config.cluster_shape,
                    block_swizzle_size=tuning_config.block_swizzle_size,
                    raster_order=tuning_config.rasterize_order,
                    AB_swapped=tuning_config.swapAB,
                    num_accum_pipeline_stages=tuning_config.num_accum_pipeline_stages,
                    num_clc_pipeline_stages=tuning_config.num_clc_pipeline_stages,
                    k_group_size=tuning_config.k_group_size,
                    num_split_k=tuning_config.num_split_k,
                    gemm_kind=GEMMKind.BMM,
                )

                logger.info("Using batched tuning config: ", matmul_config)

                blackwell_batched_matmul_tma_umma_warp_specialized[
                    transpose_b=transpose_b,
                    config=matmul_config,
                    pdl_level=pdl_level,
                ](c, a, b, ctx)

                return

    comptime configs = build_sm100_batched_matmul_configs[
        a_type, b_type, c_type, static_N, static_K, transpose_b
    ]()
    var aligned_m = align_up(m, 64) if m >= 256 else m
    var config_runtime = choose_config[
        a_type, b_type, c_type, transpose_b, gemm_kind=GEMMKind.BMM
    ](aligned_m, static_N, static_K, batch_size)

    comptime for config in configs:
        if config_runtime == config:
            logger.info("dispatching to batched matmul config: ", config)

            blackwell_batched_matmul_tma_umma_warp_specialized[
                transpose_b=transpose_b,
                config=config,
                pdl_level=pdl_level,
            ](c, a, b, ctx)
            return

    # fallback to default config
    comptime default_config = default_matmul_config_bf16_fp8[
        a_type,
        b_type,
        c_type,
        transpose_b,
        gemm_kind=GEMMKind.BMM,
    ]()

    blackwell_batched_matmul_tma_umma_warp_specialized[
        transpose_b=transpose_b,
        config=default_config,
        pdl_level=pdl_level,
    ](c, a, b, ctx)


@inline(.always)
def _blackwell_matmul_with_epilogues[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool,
    *,
    config: MatmulConfig[_, _, _, transpose_b],
    pdl_level: PDLLevel,
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor,
    b: TileTensor,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            config.c_type,
            RowMajorLayout[Int64, Int64],
            ImmAnyOrigin,
            Engine=EpilogueEngine,
        ]
    ] = None,
) raises:
    comptime if has_epilogue_fn:
        comptime assert (
            not has_compute_fn
        ), "an elementwise epilogue value excludes the other epilogues"
        blackwell_matmul_tma_umma_warp_specialized[
            transpose_b, config=config, pdl_level=pdl_level
        ](c, a, b, epilogue_fn, ctx)
    else:
        blackwell_matmul_tma_umma_warp_specialized[
            transpose_b,
            config=config,
            pdl_level=pdl_level,
            EpilogueEngine=EpilogueEngine,
            has_compute_fn=has_compute_fn,
        ](c, a, b, compute_fn, ctx, epilogue_tensor)


def sm100_heuristic_and_outliers_dispatch[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    has_epilogue_tensor: Bool = False,
    epilogue_is_1d: Bool = False,
    EpilogueEngine: TensorEngine = DefaultEngine[element_width=1],
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = True,
    outliers_only: Bool = False,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[a_type, ...],
    b: TileTensor[b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    epilogue_tensor: OptionalReg[
        TileTensor[
            c.dtype,
            RowMajorLayout[Int64, Int64],
            ImmAnyOrigin,
            Engine=EpilogueEngine,
        ]
    ] = None,
) raises -> Int:
    """Dispatches an SM100 matmul with a compute epilogue closure through the
    heuristic outlier config set.

    Wraps `select_and_launch_sm100_config` with a launch callback that invokes
    `blackwell_matmul_tma_umma_warp_specialized` directly, passing through
    `epilogue_fn` and `compute_fn`.

    Parameters:
        c_type: Output element type (inferred).
        a_type: Element type of the LHS operand `a` (inferred).
        b_type: Element type of the RHS operand `b` (inferred).
        EpilogueFnType: Type of the elementwise epilogue closure
            (inferred).
        ComputeFnType: Type of the compute epilogue closure (inferred).
        transpose_b: Whether `b` is stored transposed (defaults to
            `True`).
        pdl_level: Programmatic dependent launch level for the
            dispatched kernel (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).
        has_epilogue_tensor: Whether an epilogue tensor is supplied for
            the TMA epilogue load path (defaults to `False`).
        epilogue_is_1d: Whether the epilogue tensor is treated as
            1D rather than row-major 2D (defaults to `False`).
        EpilogueEngine: Engine of the epilogue tensor (defaults to
            `DefaultEngine[element_width=1]`).
        has_epilogue_fn: Whether `epilogue_fn` stores the output; excludes
            `has_epilogue_tensor` (defaults to `False`).
        has_compute_fn: Whether to apply `compute_fn`. When False,
            `compute_fn` is ignored (defaults to `True`).
        outliers_only: Whether to return `DISPATCH_MISS` for a shape no
            outlier row covers instead of trying the heuristic (defaults
            to `False`).
    Args:
        c: Output matrix as a rank-2 mutable `TileTensor` of shape
            `[M, N]`.
        a: LHS input matrix as a rank-2 `TileTensor` of shape `[M, K]`.
        b: RHS input matrix as a rank-2 `TileTensor` of shape `[K, N]`,
            or `[N, K]` when `transpose_b` is set.
        epilogue_fn: Stores each output value. Ignored unless
            `has_epilogue_fn`.
        compute_fn: Compute epilogue, for example a static scale, applied
            to each output value before it is stored.
        ctx: Device context used to enqueue the selected kernel.
        epilogue_tensor: Optional row-major epilogue tensor of the
            same dtype as `c`, consumed by the TMA epilogue load path
            (defaults to `None`).

    Returns:
        `DISPATCH_HIT` when a kernel was launched, `DISPATCH_MISS` otherwise.
    """
    comptime assert not (
        has_epilogue_fn and has_epilogue_tensor
    ), "an elementwise epilogue value excludes the TMA epilogue load"

    @inline(.always)
    def launch_callback[
        config: MatmulConfig[...]
    ](
        c_tensor: TileTensor[mut=True, c_type, ...],
        a_tensor: TileTensor[a_type, ...],
        b_tensor: TileTensor[b_type, ...],
        dispatch_ctx: DeviceContext,
        dispatch_epilogue_tensor: OptionalReg[
            TileTensor[
                c_type,
                RowMajorLayout[Int64, Int64],
                ImmAnyOrigin,
                Engine=EpilogueEngine,
            ]
        ],
    ) raises {var epilogue_fn, var compute_fn}:
        comptime assert (
            config.a_type == a_type
            and config.b_type == b_type
            and config.c_type == c_type
            and config.transpose_b == transpose_b
        ), "Selected matmul config must match the dispatched operands"
        _blackwell_matmul_with_epilogues[
            config.transpose_b,
            config=config,
            pdl_level=pdl_level,
            EpilogueEngine=EpilogueEngine,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](
            c_tensor,
            a_tensor,
            b_tensor,
            epilogue_fn,
            compute_fn,
            dispatch_ctx,
            epilogue_tensor=rebind[
                OptionalReg[
                    TileTensor[
                        config.c_type,
                        RowMajorLayout[Int64, Int64],
                        ImmAnyOrigin,
                        Engine=EpilogueEngine,
                    ]
                ]
            ](dispatch_epilogue_tensor),
        )

    return select_and_launch_sm100_config[
        transpose_b,
        pdl_level,
        has_epilogue_tensor=has_epilogue_tensor,
        epilogue_is_1d=epilogue_is_1d,
        has_compute_fn=has_compute_fn,
        has_epilogue_fn=has_epilogue_fn,
        outliers_only=outliers_only,
    ](launch_callback, c, a, b, ctx, epilogue_tensor)
