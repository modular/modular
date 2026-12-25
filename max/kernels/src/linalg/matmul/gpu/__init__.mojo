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
"""Provides the GPU matmul dispatch entry point and hardware-specific kernel selection."""
from std.math import align_down, ceildiv
from std.sys import (
    align_of,
    get_defined_bool,
    get_defined_int,
    has_accelerator,
    has_amd_rdna_gpu_accelerator,
    simd_width_of,
    size_of,
)
from std.sys.info import CompilationTarget, _accelerator_arch

from std.algorithm.functional import tile_and_unswitch

from max.algorithm.functional import elementwise
from max.gpu import global_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import PDLLevel
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.host.info import A100, B200, H100, MI355X, default_accelerator
from layout import (
    Coord,
    Idx,
    DefaultEngine,
    TensorLayout,
    TensorEngine,
    TileTensor,
    row_major,
)
from layout.tensor_core import get_mma_shape
from std.utils.coord import Coord
from std.logger import Logger
from std.utils.numerics import get_accum_type
from ...gemv import (
    GEMVAlgorithm,
    gemm_mma_cpasync,
    gemv_gpu,
    gemv_gpu_dispatch,
    _amd_small_m_gemv_route,
    _is_amd_small_m_gemv,
)
from ...utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    GemmShape,
    no_compute_fn,
    no_epilogue_fn,
)
from ...utils_gpu import (
    MatmulConfig,
    MatmulKernels,
    _apple_m5_allow_lossy_f32_matmul,
    _bk_base,
    select_config,
    _vendor_blas_fallback_disabled,
)
from ..vendor.matmul import matmul as matmul_vendor
from ._multistage_gemm_gpu import (
    multistage_gemm_kernel,
    multistage_gemm_kernel_compute_fn,
    multistage_gemm_kernel_epilogue_fn,
    multistage_gemm_split_k_kernel,
)
from .apple import enqueue_apple_matmul
from .apple.gemv import (
    apple_gemv_small_batch_supported,
    enqueue_apple_gemv,
)
from .amd import (
    AMDMatmul,
    AMDPingPongMatmul,
    KernelConfig,
    amd_4wave_split_k_matmul,
    structured_4wave_matmul,
    SplitKWorkspace,
)
from .amd_rdna import (
    gemm_kernel_rdna,
    gemm_kernel_rdna_compute_fn,
    gemm_kernel_rdna_epilogue_fn,
)
from .apple import enqueue_apple_matmul_8x8
from .portable import enqueue_portable_gemm, supports_portable_gemm
from .sm80.dispatch import create_matmul_configs_ampere
from .sm90.dispatch import matmul_dispatch_sm90
from .sm100_structured.default.dispatch import matmul_dispatch_sm100
from .sm100_structured.default.matmul import matmul_sm100_fallback

comptime logger = Logger()


@__name(t"matmul_kernel_{c_type}_{a_type}_{b_type}_{tile_size}")
def matmul_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    tile_size: Int,
    s_type: DType = get_accum_type[c_type](),
](
    c_ptr: MutPointer[Scalar[c_type], MutAnyOrigin],
    a_ptr: ImmPointer[Scalar[a_type], ImmAnyOrigin],
    b_ptr: ImmPointer[Scalar[b_type], ImmAnyOrigin],
    m_dev: Int32,
    n_dev: Int32,
    k_dev: Int32,
):
    """Matrix Multiplication using shared memory.
    This version loads blocks of size tile_size x tile_size from A and B
    and updates a tile_size x tile_size in C.
    The thread block should have shape (tile_size, tile_size, 1). Each
    thread is mapped one element in C. The grid should have shape
    (N/tile_size, M/tile_size, 1). N is the first dimension for coalesced
    access.

    Parameters:
        c_type: DType of the output matrix C elements.
        a_type: DType of the input matrix A elements.
        b_type: DType of the input matrix B elements.
        tile_size: Side length, in elements, of the square shared-memory
            tile loaded from A and B and written to C.
        s_type: DType used for the inner accumulation (defaults to the
            accumulator type for `c_type`).

    Args:
        c_ptr: Pointer to the row-major output matrix C of shape `(m, n)`.
        a_ptr: Pointer to the row-major input matrix A of shape `(m, k)`.
        b_ptr: Pointer to the row-major input matrix B of shape `(k, n)`.
        m_dev: Number of rows of A and C.
        n_dev: Number of columns of B and C.
        k_dev: Contraction dimension: columns of A and rows of B.
    """
    # `Int` is not device-passable; widen the fixed-width args.
    var m = Int(m_dev)
    var n = Int(n_dev)
    var k = Int(k_dev)
    var a = TileTensor(
        a_ptr,
        row_major(m, k),
    )
    var b = TileTensor(
        b_ptr,
        row_major(k, n),
    )
    var c = TileTensor(
        c_ptr,
        row_major(m, n),
    )

    # Allocate A, B tile in shared memory.
    @__address_space(.shared)
    var a_shared_storage = Array[Scalar[a_type], tile_size * tile_size](
        uninitialized=True
    )
    var a_shared = a_shared_storage.unsafe_ptr()
    @__address_space(.shared)
    var b_shared_storage = Array[Scalar[b_type], tile_size * tile_size](
        uninitialized=True
    )
    var b_shared = b_shared_storage.unsafe_ptr()

    # Global index in C.
    # These are the same indices in A and B when loading to SRAM.
    # Map thread x to column for coalesced access in B.
    var col = global_idx.x
    var row = global_idx.y

    # Local index in the c sub-matrix updated by current block.
    var localCol = thread_idx.x
    var localRow = thread_idx.y

    # Result of current thread in C.
    var result = Scalar[s_type](0)

    var K_roundbytile = align_down(k, tile_size)
    # Can't use 0 as tile size so set to 1 when the remainder is 0.
    var K_remainder = k - K_roundbytile if k - K_roundbytile > 0 else 1

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def update_tile[
        full_tile: Bool
    ](offset: Int, end: Int, tile_size: Int) {
        var row,
        var localCol,
        var a,
        var b,
        var localRow,
        var col,
        var a_shared,
        var b_shared,
        mut result,
        imm,
    }:
        # If K is not multiple of tile_size, the last tile contains less than
        # tile_size elements. The thread block needs to take addition bound check
        # when loading elements into shared memory.

        # Load A tile into shared memory.
        var a_val: Scalar[a_type]

        comptime if not full_tile:
            a_val = a[row, offset + localCol] if (
                row < m and offset + localCol < k
            ) else 0.0
        else:
            a_val = a[row, offset + localCol] if row < m else 0.0
        a_shared.unsafe_offset(localRow * tile_size + localCol)[] = a_val

        # Load B tile into shared memory.
        var b_val: Scalar[b_type]

        comptime if not full_tile:
            b_val = b[offset + localRow, col] if (
                col < n and offset + localRow < k
            ) else 0.0
        else:
            b_val = b[offset + localRow, col] if col < n else 0.0
        b_shared.unsafe_offset(localRow * tile_size + localCol)[] = b_val

        barrier()

        for kk in range(tile_size):
            result += (
                a_shared.unsafe_offset(localRow * tile_size + kk)[].cast[
                    s_type
                ]()
                * b_shared.unsafe_offset(kk * tile_size + localCol)[].cast[
                    s_type
                ]()
            )

        barrier()

    tile_and_unswitch(
        0, k, tile_size, K_remainder, workgroup_function=update_tile
    )

    if row < m and col < n:
        c[row, col] = result.cast[c_type]()


@__name(
    t"matmul_kernel_naive_{c_type}_{a_type}_{b_type}_{transpose_b}_{BLOCK_DIM}",
)
def matmul_kernel_naive[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout_type: TensorLayout,
    a_layout_type: TensorLayout,
    b_layout_type: TensorLayout,
    BLOCK_DIM: Int,
    transpose_b: Bool = False,
    s_type: DType = get_accum_type[c_type](),
    c_engine: TensorEngine = DefaultEngine[element_width=1],
    a_engine: TensorEngine = DefaultEngine[element_width=1],
    b_engine: TensorEngine = DefaultEngine[element_width=1],
](
    c: TileTensor[c_type, c_layout_type, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout_type, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout_type, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
):
    _matmul_kernel_naive_impl[
        BLOCK_DIM=BLOCK_DIM,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        s_type=s_type,
    ](c, a, b, m, n, k, no_epilogue_fn, no_compute_fn)


@__name(
    t"matmul_kernel_naive_epilogue_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{BLOCK_DIM}",
)
def matmul_kernel_naive_epilogue_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout_type: TensorLayout,
    a_layout_type: TensorLayout,
    b_layout_type: TensorLayout,
    EpilogueFnType: ElementwiseEpilogueFn,
    BLOCK_DIM: Int,
    transpose_b: Bool = False,
    s_type: DType = get_accum_type[c_type](),
    c_engine: TensorEngine = DefaultEngine[element_width=1],
    a_engine: TensorEngine = DefaultEngine[element_width=1],
    b_engine: TensorEngine = DefaultEngine[element_width=1],
](
    c: TileTensor[c_type, c_layout_type, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout_type, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout_type, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    _matmul_kernel_naive_impl[
        BLOCK_DIM=BLOCK_DIM,
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        s_type=s_type,
    ](c, a, b, m, n, k, epilogue_fn, no_compute_fn)


@__name(
    t"matmul_kernel_naive_compute_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{BLOCK_DIM}",
)
def matmul_kernel_naive_compute_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout_type: TensorLayout,
    a_layout_type: TensorLayout,
    b_layout_type: TensorLayout,
    ComputeFnType: ElementwiseComputeFn,
    BLOCK_DIM: Int,
    transpose_b: Bool = False,
    s_type: DType = get_accum_type[c_type](),
    c_engine: TensorEngine = DefaultEngine[element_width=1],
    a_engine: TensorEngine = DefaultEngine[element_width=1],
    b_engine: TensorEngine = DefaultEngine[element_width=1],
](
    c: TileTensor[c_type, c_layout_type, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout_type, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout_type, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    _matmul_kernel_naive_impl[
        BLOCK_DIM=BLOCK_DIM,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        s_type=s_type,
    ](c, a, b, m, n, k, no_epilogue_fn, compute_fn)


@inline(.always)
def _matmul_kernel_naive_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout_type: TensorLayout,
    a_layout_type: TensorLayout,
    b_layout_type: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    BLOCK_DIM: Int,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    s_type: DType,
](
    c: TileTensor[c_type, c_layout_type, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout_type, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout_type, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _m = Int(m)
    var _n = Int(n)
    var _k = Int(k)
    comptime assert c.flat_rank == 2, "expected 2D tensor for c"
    comptime assert a.flat_rank == 2, "expected 2D tensor for a"
    comptime assert b.flat_rank == 2, "expected 2D tensor for b"

    var x = global_idx.x
    var y = global_idx.y

    if x >= _m or y >= _n:
        return

    var accum = Scalar[s_type]()

    comptime if transpose_b:
        for i in range(_k):
            accum += (
                a.load[width=1]((x, i)).cast[s_type]()
                * b.load[width=1]((y, i)).cast[s_type]()
            )

    else:
        for i in range(_k):
            accum += (
                a.load[width=1]((x, i)).cast[s_type]()
                * b.load[width=1]((i, y)).cast[s_type]()
            )
    comptime if has_epilogue_fn:
        epilogue_fn[c_type, 1, alignment=1]((x, y), accum.cast[c_type]())
    else:
        var out = accum.cast[c_type]()
        comptime if has_compute_fn:
            out = compute_fn[c_type, 1, alignment=1]((x, y), out)
        c[x, y] = out


@inline(.always)
def enqueue_matmul_kernel_naive[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Enqueues `matmul_kernel_naive`, storing through `epilogue_fn` when
    `has_epilogue_fn` is set, or storing `compute_fn` of each output when
    `has_compute_fn` is set.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: Whether `b` is stored as (N, K).
        has_epilogue_fn: Whether `epilogue_fn` stores the output.
        has_compute_fn: Whether `compute_fn` maps the output before it is
            stored.

    Args:
        c: Rank-2 output tensor.
        a: Rank-2 left operand.
        b: Rank-2 right operand.
        epilogue_fn: Value epilogue, used when `has_epilogue_fn` is set.
        compute_fn: Value compute epilogue, used when `has_compute_fn` is
            set.
        ctx: Device context for the launch.
    """
    comptime BLOCK_DIM = 16
    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K

    comptime if has_epilogue_fn:
        comptime kernel = matmul_kernel_naive_epilogue_fn[
            c.dtype,
            a.dtype,
            b.dtype,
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
                grid_dim=(ceildiv(m, BLOCK_DIM), ceildiv(n, BLOCK_DIM)),
                block_dim=(BLOCK_DIM, BLOCK_DIM),
            ),
            host_args=(epilogue_fn,),
        )
    elif has_compute_fn:
        comptime kernel = matmul_kernel_naive_compute_fn[
            c.dtype,
            a.dtype,
            b.dtype,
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
                grid_dim=(ceildiv(m, BLOCK_DIM), ceildiv(n, BLOCK_DIM)),
                block_dim=(BLOCK_DIM, BLOCK_DIM),
            ),
            host_args=(compute_fn,),
        )
    else:
        comptime kernel = matmul_kernel_naive[
            c.dtype,
            a.dtype,
            b.dtype,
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
                grid_dim=(ceildiv(m, BLOCK_DIM), ceildiv(n, BLOCK_DIM)),
                block_dim=(BLOCK_DIM, BLOCK_DIM),
            ),
        )


def _amdgpu_get_mma_shape[
    dtype: DType, transpose_b: Bool
]() -> Tuple[Int, Int, Int]:
    comptime if transpose_b and _accelerator_arch() == "amdgpu:gfx950":
        comptime if dtype.is_half_float():
            return (16, 16, 32)

    return get_mma_shape[dtype, DType.float32]()


def _amdgpu_matmul_config_from_block_shape[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    transpose_b: Bool,
    K: Int,
    pdl_level: PDLLevel = PDLLevel(),
](block_shape: Tuple[Int, Int]) -> MatmulConfig[
    a_type, b_type, c_type, transpose_b
]:
    comptime max_num_warps: Int = 4

    var block_m = block_shape[0]
    var block_n = block_shape[1]
    var block_k = _bk_base[a_type, True]()
    var num_warps: Int = 1
    var num_warp_k_partitions: Int = 1

    # TODO(KERN-2432): Merge these configurations into the below logic.
    # Both need K >= 2 * BK: the AMD kernel loads two K tiles before its loop.
    if block_m == 16 and a_type.is_float8() and transpose_b:
        if block_n == 32 and K >= 2 * 256:
            return MatmulConfig[a_type, b_type, c_type, transpose_b](
                block_tile_shape=(16, 32, 256),
                warp_tile_shape=(16, 32, 256),
                mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
                num_pipeline_stages=1,
                num_warp_k_partitions=4,
                pdl_level=pdl_level,
            )
        if block_n == 64 and K >= 2 * 1024:
            return MatmulConfig[a_type, b_type, c_type, transpose_b](
                block_tile_shape=(16, 64, 1024),
                warp_tile_shape=(16, 16, 1024),
                mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
                num_pipeline_stages=1,
                num_warp_k_partitions=1,
                pdl_level=pdl_level,
            )

    if block_m <= 32 and block_n <= 32:
        # Attempt to increase the number of warp_k partitions to improve processor
        # utilization. A single warp needs to read two block_k buffers, so double
        # that in order to expand the number of warp_k partitions.
        var test_k = 2 * (block_k * 2)
        while num_warps < max_num_warps and (K % test_k) == 0:
            num_warp_k_partitions *= 2
            num_warps *= 2
            test_k *= 2
    else:
        # Improve shared memory utilization by expanding block_k, but only if K is
        # a multiple of that expanded block_k size AND the pipeline prologue
        # (depth 2) still fits: K >= 2 * new_block_k.
        if (K % (block_k * 2)) == 0 and K >= 2 * (block_k * 2):
            var smem_a = block_m * block_k * size_of[a_type]()
            var smem_b = block_n * block_k * size_of[b_type]()
            if smem_a + smem_b <= 32 * 1024:
                block_k *= 2

    var block_tile_shape = (block_m, block_n, block_k)
    var warp_tile_shape = block_tile_shape

    # Warp partition block_m and block_n.
    comptime for i in reversed(range(2)):
        if (
            block_tile_shape[i] >= 32
            and block_tile_shape[i] % 32 == 0
            and num_warps < max_num_warps
        ):
            warp_tile_shape[i] = block_tile_shape[i] // 2
            num_warps *= 2

    return MatmulConfig[a_type, b_type, c_type, transpose_b](
        block_tile_shape=block_tile_shape,
        warp_tile_shape=warp_tile_shape,
        mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
        num_pipeline_stages=1,
        num_warp_k_partitions=num_warp_k_partitions,
        pdl_level=pdl_level,
    )


def _amdgpu_matmul_build_block_shape_list[N: Int]() -> List[Tuple[Int, Int]]:
    comptime sm_count = default_accelerator().gpu_info().sm_count

    comptime block_sizes_alias = [16, 32, 64, 96, 128, 160, 192, 224, 256]
    comptime len_block_sizes = len(block_sizes_alias)

    var block_sizes = materialize[block_sizes_alias]()
    var emit_block_shape = Array[Bool, len_block_sizes * len_block_sizes](
        fill=False
    )

    @inline(.always)
    def process_m(m: Int) {mut emit_block_shape, imm}:
        var best_score = Int.max
        var best_idx = 0
        var idx = 0

        for block_m in block_sizes:
            var m_blocks = ceildiv(m, block_m)

            for block_n in block_sizes:
                var n_blocks = ceildiv(N, block_n)

                var total_blocks = m_blocks * n_blocks
                var batch, extra = divmod(total_blocks - 1, sm_count)
                var score = batch * sm_count + (sm_count - extra - 1)

                if score < best_score or (
                    score == best_score and emit_block_shape[idx]
                ):
                    best_score = score
                    best_idx = idx

                idx += 1

        emit_block_shape[best_idx] = True

    for m in range(16, 1024, 16):
        process_m(m)
    for m in range(1024, 8192, 32):
        process_m(m)

    var block_shape_list = List[Tuple[Int, Int]]()

    for idx in range(len(emit_block_shape)):
        if not emit_block_shape[idx]:
            continue

        var idx_m, idx_n = divmod(idx, len_block_sizes)

        block_shape_list.append((block_sizes[idx_m], block_sizes[idx_n]))

    return block_shape_list^


def _amd_bm16_small_m_block_n[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Int:
    """Returns the block_n width of the unsplit BM16 small-M bf16 band on
    gfx950, or 0 when the dispatch keeps its default arm.

    At decode M the wide-N split-K plus reduce launch (N/64 * num_splits
    CTAs) and the auto-scored BN64+ tile leave the GPU underfilled; a
    single BM16 x BN16/BN32 `AMDMatmul` launch covers N in one pass of
    N/BN * ceil(M/16) CTAs and measures 5-35% faster in the bands below
    (MI355X bf16 re-measure, cold medians; the warm median wins at
    every routed edge too). Outside them the default arm wins, ties
    within noise, or the warm ordering flips, so the default arm is
    kept:

    - 8192 < N < 16384, K >= 4096 (K % 1024 == 0): 2 <= m <= 16 -> BN16
      (the 8448x7168 dense MLP gate). Both edges keep the default arm:
      the N cap is the CTA-fill point, where the auto-scored BN64 tile
      already issues a full 256-CTA wave and runs at the HBM floor, and
      past it the band arm measured slower cold and warm (the 20480x7168
      LM head); at N = 8192 the 4-wave gate below still fires, so the
      base launch there is split-K(2), which the band never measured
      against.
    - 4096 <= N < 8192, K >= 4096 (K % 1024 == 0): 4 <= m <= 16 -> BN16
      (the 4608x7168 KDA qkv; m = 2..3 and m >= 17 keep the split-K arm:
      BN32 wins cold by ~4% at m = 17..24 but loses warm by +24%, and
      the split-K arm wins warm at m = 32).
    - N == 7168, 3584 <= K < 4096: 24 <= m <= 48 -> BN32 (the 7168x3584
      MoE exit, which carries the residual-add epilogue).
    - N == 7168, K == 1536: m == 48 -> BN32 (the 7168x1536 o_proj row;
      m = 24..32 wins cold by ~13% but the warm ordering flips, and the
      shallower 7168x768 row also flips warm at m = 48 (+7.7%), so both
      keep the default arm). K outside {3584, 1536} in (0, 4096) was
      never measured and keeps the default arm. N is pinned to the
      measured family: a wider N range here would admit shapes the
      probe never measured.

    bf16 output only; other c_type keep the default arm.
    """
    comptime if _accelerator_arch() != "amdgpu:gfx950":
        return 0
    comptime if not (
        a_type == .bfloat16 and b_type == .bfloat16 and c_type == .bfloat16
    ):
        return 0

    comptime wide_k = static_K >= 4096 and static_K % 1024 == 0

    if wide_k and 8192 < static_N < 16384 and 2 <= m <= 16:
        return 16

    if wide_k and 4096 <= static_N < 8192 and 4 <= m <= 16:
        return 16

    if static_N == 7168 and static_K < 4096:
        if 3584 <= static_K and 24 <= m <= 48:
            return 32
        if static_K == 1536 and m == 48:
            return 32

    return 0


def _amd_k31_warpk_tile_config[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool,
    pdl_level: PDLLevel,
]() -> MatmulConfig[a_type, b_type, c_type, transpose_b]:
    """The unsplit `16x32x128` tile with four warp-K partitions that both the
    K3.1 decode band and the merged MoE entry launch. One definition, so a
    retune cannot leave one of them stale. `AMDMatmul` ignores
    `num_pipeline_stages`; 2 is a placeholder."""
    return MatmulConfig[a_type, b_type, c_type, transpose_b](
        block_tile_shape=(16, 32, 128),
        warp_tile_shape=(16, 32, 128),
        mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
        num_pipeline_stages=2,
        num_warp_k_partitions=4,
        pdl_level=pdl_level,
    )


def _amd_k31_merged_entry_f32_tile[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Int:
    """Returns 1 when K3.1's merged MoE entry takes the unsplit 16x32x128
    four-partition multistage tile on gfx950, or 0 to keep the default arm.

    The entry GEMM concatenates the routed latent, the shared gate/up and the
    896-wide router gate into one (M, 6016) x (6016, 7168) product, and its
    `C` is fp32 because the router logits must keep their fp32 accumulation.
    That dtype is why no small-M band above covers it: the BM16 bands require
    a bf16 output, and the static-K GEMV band, which does admit an fp32 output
    for a bf16 input, caps N at 4608 on gfx950 (`_is_amd_small_m_gemv`), so
    N = 6016 is outside it. The shape therefore falls through to the 4-wave
    split-K(4) arm (BM = BN = 64) and its second `split_k_reduce` launch. A
    single unsplit 16x32x128 launch with four warp-K partitions is one launch
    instead of two, and covers N in 6016 // 32 = 188 CTAs once per M tile
    against the split-K arm's 4 x 6016 // 64 = 376.

    The band is 4 <= m <= 16. Every m in 1..16 launches the same single M
    tile, so the grid is identical across the band, and it doubles at M = 17
    (376 CTAs), where the split-K arm's shorter K per split is faster. The
    lower edge sits below the lowest probed M.
    """
    comptime if _accelerator_arch() != "amdgpu:gfx950":
        return 0
    comptime if not (
        a_type == .bfloat16 and b_type == .bfloat16 and c_type == .float32
    ):
        return 0

    if static_N == 6016 and static_K == 7168 and 4 <= m <= 16:
        return 1

    return 0


def _amd_k31_decode_warpk_tile[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Bool:
    """Returns whether this launch takes the K3.1 decode tile (`block
    16x32x128`, warp tile == block tile, 4 warp-K partitions), or `False` to
    keep the existing route.

    A bf16 decode GEMM at small M is a weight stream: `B` is tens of MB and
    `A` is under 700 KB, so the launch is bound by how many bytes each warp
    has in flight. The `AMDMatmul` small-M arms stage `block K 64 x 4 warp-K
    partitions` = 256 elements per iteration; this tile stages 512 (128 x 4).
    `AMDMatmul` keeps one single-buffered shared tile per operand and ignores
    `num_pipeline_stages`, so the wider chunk is the only difference; the
    config sets the field only because `MatmulConfig` requires a value.

    The route covers these (N, K) families, all bf16 on gfx950:

    - N=6288 K=7168 (packed q|k|v|g|b) and N=7168 K=3584 (MoE exit), for
      6 <= m <= 16.
    - N=6400 K=1536 (DSA q_b) and N=7168 K=1536 (`o_proj`), for
      6 <= m <= 24.

    Every band starts at M = 6 because b1 with K = 5 speculation is 6 rows;
    M = 2..5 keep their previous route. Each family is bounded to the largest
    M at which this tile beats the arm it replaces, and above that bound it
    falls through to that arm. The `o_proj` in particular keeps the BM16 x
    BN32 band at M = 48 (`_amd_bm16_small_m_block_n`), which an unbounded
    route would shadow. M = 1 never arrives here: the GEMV intercept above
    takes it. N = 2112 K = 7168 (`mla_q_b`) is excluded because BN = 32
    launches too few CTAs there.
    """
    comptime if _accelerator_arch() != "amdgpu:gfx950":
        return False
    comptime if not (
        a_type == .bfloat16 and b_type == .bfloat16 and c_type == .bfloat16
    ):
        return False
    # Bound each pinned family to the M range it was measured at (M >= 6),
    # capped by the largest measured M at which it wins. Every pinned K (7168,
    # 3584, 1536) is a multiple of the 4 x 128-wide K chunks the partitions
    # stage, so no separate K guard is needed.
    if m < 6 or m > 24:
        return False
    comptime if (
        (static_N == 6288 and static_K == 7168)
        or (static_N == 7168 and static_K == 3584)
    ):
        return m <= 16
    comptime if (
        (static_N == 6400 and static_K == 1536)
        or (static_N == 7168 and static_K == 1536)
    ):
        return True
    return False


def _amd_k31_narrow_k[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Bool:
    """Whether the narrow-K bf16 decode arm owns this shape and row count.

    The arm covers one shape: the MoE exit projection (N=7168, K=1216) for
    2 <= m <= 64. It launches `AMDMatmul` with block (16, 16) and block_k 128.
    Compared with the default block (16, 32) and block_k 64, that doubles the
    CTA count and halves the K-loop trip count, which fills the GPU better at
    decode M.

    K is pinned to 1216 instead of a `<= 1280` band because the neighboring
    o_proj (N=7168, K=1536) gains nothing from this tile. gfx950 and bf16
    output only.
    """
    comptime if _accelerator_arch() != "amdgpu:gfx950":
        return False
    comptime if not (
        a_type == .bfloat16 and b_type == .bfloat16 and c_type == .bfloat16
    ):
        return False

    comptime if static_N == 7168 and static_K == 1216:
        return 2 <= m <= 64

    return False


def _amd_k31_small_m_tile[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Int:
    """Returns which decode tile the K3.1 bands launch, or 0 to keep the
    auto-scored block shape.

    The auto-scored arm (`_amdgpu_matmul_build_block_shape_list`) ranks a
    candidate by how many CTAs sit idle in the last wave. It prefers the tile
    that exactly fills a 256-CTA wave even when every CTA does a fraction of
    the work. Two shapes lose the most to that rule:

    - N == 7168, K == 1536 (the `o_proj`): the scorer picks BM16 x BN224.
      Larger M gets a squarer tile instead:
      M ==  64 -> code 1, `AMDMatmul` BM16 x BN64
      M == 128 -> code 2, `AMDMatmul` BM64 x BN64
      M == 256 -> code 3, `AMDMatmul` BM64 x BN128
      M == 32 and every other M keep the scorer, whose pick is already close
      to the best tile there.
    - N == 8448, K == 7168 (the dense-MLP gate+up, 8448 = 2 x 4224): N is
      past the 4-wave gate's N <= 8192 cap, so the scorer picks a BM32 tile
      and the 4-wave split-K arm is unreachable. These bands route to it:
      17 <= m <= 64   -> code 4, 4-wave split-K(4), BM = BN = 64
      65 <= m <= 128  -> code 5, 4-wave split-K(2), BM = BN = 128
      129 <= m <= 256 -> code 6, 4-wave split-K(4), BM = BN = 128, BK = 64
      m <= 16 keeps the BM16 small-M band, and m > 256 keeps the scorer.

    Both bands are pinned to their (N, K) family and to the listed M ranges;
    every other shape and M keeps the auto-scored pick. gfx950 and bf16
    output only.
    """
    comptime if _accelerator_arch() != "amdgpu:gfx950":
        return 0
    comptime if not (
        a_type == .bfloat16 and b_type == .bfloat16 and c_type == .bfloat16
    ):
        return 0

    comptime if static_N == 7168 and static_K == 1536:
        if m == 64:
            return 1
        if m == 128:
            return 2
        if m == 256:
            return 3
        return 0

    comptime if static_N == 8448 and static_K == 7168:
        if 17 <= m <= 64:
            return 4
        if 65 <= m <= 128:
            return 5
        if 129 <= m <= 256:
            return 6

    return 0


@inline(.always)
def _matmul_gpu[
    *,
    use_tensor_core: Bool = False,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    row_invariant: Bool = False,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    ctx: DeviceContext,
) raises:
    """GPU matmul dispatch entry point. Routes to the appropriate kernel
    based on hardware capabilities and tensor properties.

    `use_tf32=False` requires IEEE-fp32 multiplies for fp32 inputs instead
    of TF32 tensor-core truncation; it is implemented for the SM100 dispatch
    only, and only for shapes the fp32 split-K GEMV supports (compile-time
    error otherwise).

    `row_invariant=True` keeps a one-row BF16 `transpose_b` matmul off the
    GEMV and on the multi-row dispatch; it applies to the SM100 dispatch only.
    It removes that one arm: the heuristic below still picks its kernel and its
    `num_split_k` from tables bucketed in `m`, so rows in different buckets
    reduce K in a different order. See `mo.matmul.row_invariant`.
    """
    _matmul_gpu_impl[
        use_tensor_core=use_tensor_core,
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=False,
        has_compute_fn=False,
        row_invariant=row_invariant,
    ](c, a, b, no_epilogue_fn, no_compute_fn, ctx)


def _matmul_gpu[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    *,
    use_tensor_core: Bool = False,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """GPU matmul dispatch that stores the output through `epilogue_fn`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        use_tensor_core: Whether to use tensor cores where available.
        transpose_b: Whether `b` is stored as `(N, K)`.
        use_tf32: Whether fp32 inputs may use TF32 tensor cores.
        pdl_level: Programmatic dependent launch level.

    Args:
        c: Rank-2 tensor of shape `(M, N)`. Some dispatch paths use it as
            scratch for the product.
        a: Rank-2 input tensor of shape `(M, K)`.
        b: Rank-2 input tensor of shape `(K, N)`, or `(N, K)` when
            `transpose_b` is set.
        epilogue_fn: Stores each output index and chunk.
        ctx: Device context used to launch the kernels.
    """
    _matmul_gpu_impl[
        use_tensor_core=use_tensor_core,
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=True,
        has_compute_fn=False,
    ](c, a, b, epilogue_fn, no_compute_fn, ctx)


def _matmul_gpu[
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    use_tensor_core: Bool = False,
    transpose_b: Bool = False,
    use_tf32: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """GPU matmul dispatch that stores `compute_fn(idx, a @ b)` into `c`.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).
        use_tensor_core: Whether to use tensor cores where available.
        transpose_b: Whether `b` is stored as `(N, K)`.
        use_tf32: Whether fp32 inputs may use TF32 tensor cores.
        pdl_level: Programmatic dependent launch level.

    Args:
        c: Rank-2 output tensor of shape `(M, N)`.
        a: Rank-2 input tensor of shape `(M, K)`.
        b: Rank-2 input tensor of shape `(K, N)`, or `(N, K)` when
            `transpose_b` is set.
        compute_fn: Maps each output index and value to the value to store.
        ctx: Device context used to launch the kernels.
    """
    _matmul_gpu_impl[
        use_tensor_core=use_tensor_core,
        transpose_b=transpose_b,
        use_tf32=use_tf32,
        pdl_level=pdl_level,
        has_epilogue_fn=False,
        has_compute_fn=True,
    ](c, a, b, no_epilogue_fn, compute_fn, ctx)


def _portable_gemm_enabled[target: CompilationTarget]() -> Bool:
    """Returns whether the dispatch on `target` can use the portable kernel in
    place of the naive one.

    The portable kernel is off unless the `MODULAR_ENABLE_PORTABLE_MATMUL`
    compile define is true, for example with
    `mojo -D MODULAR_ENABLE_PORTABLE_MATMUL=true`. It is tested only on NVIDIA,
    AMD and Apple GPUs, so any other accelerator keeps the naive kernel.
    """
    return get_defined_bool["MODULAR_ENABLE_PORTABLE_MATMUL", False]() and (
        target.is_nvidia_gpu() or target.is_amd_gpu() or target.is_apple_gpu()
    )


def _prefer_portable_gemm[
    target: CompilationTarget, *, has_epilogue_fn: Bool
](c: TileTensor, a: TileTensor, b: TileTensor) -> Bool:
    """Returns whether the dispatch on `target` uses the portable kernel, not
    the naive one, for these operands.

    A thin output leaves most of a block's tile idle, so the kernel with one
    thread for each element, which also takes any stride, can be faster.
    Apple's limit is where the naive kernel stops being faster. NVIDIA and AMD
    keep a margin over B200 and MI355, the only GPUs of theirs that were
    measured.
    """
    comptime tiled_on_thin = target.is_amd_gpu() or target.is_apple_gpu()
    comptime min_m = 1 if tiled_on_thin else 16
    comptime min_n = 8 if tiled_on_thin else 16
    return (
        Int(c.dim[0]()) >= min_m
        and Int(c.dim[1]()) >= min_n
        and supports_portable_gemm[has_epilogue_fn=has_epilogue_fn](c, a, b)
    )


def _matmul_gpu_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    use_tensor_core: Bool,
    transpose_b: Bool,
    use_tf32: Bool,
    pdl_level: PDLLevel,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    row_invariant: Bool = False,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert not row_invariant or not (
        has_epilogue_fn or has_compute_fn
    ), "row_invariant covers the plain matmul only"
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "pass either epilogue_fn or compute_fn, not both"
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"
    comptime assert c.flat_rank == 2, "c must have a non-nested layout"
    comptime assert a.flat_rank == 2, "a must have a non-nested layout"
    comptime assert b.flat_rank == 2, "b must have a non-nested layout"

    comptime c_type = c.dtype
    comptime a_type = a.dtype
    comptime b_type = b.dtype

    # Fail loudly instead of silently ignoring the precision request on
    # targets whose fp32 matmul paths have no TF32 opt-out wired up.
    comptime assert (
        use_tf32 or a_type != .float32 or ctx.target._has_blackwell_tcgen05()
    ), "use_tf32=False is only implemented for the SM100 matmul dispatch"

    # Pre-Volta NVIDIA (Maxwell sm_5x, Pascal sm_6x) has no tensor cores and no
    # ldmatrix/mma.sync/cp.async, so the tensor-core kernels below cannot be elaborated for those
    # targets even though the runtime shape check would skip them. Keep them out of the module.
    comptime nvidia_no_tensor_cores = (
        ctx.target.is_nvidia_gpu() and ctx.default_device_info.compute < 7.0
    )

    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K

    logger.info("---- MATMUL GPU execution started ----")
    logger.info("MxNxK: ", m, "x", n, "x", k, sep="")
    logger.info("Data types: A=", a_type, " B=", b_type, " C=", c_type)
    logger.info("Device: ", ctx.device().get_name())
    logger.info(
        "Transpose B: ",
        transpose_b,
        " Use Tensor Core: ",
        use_tensor_core,
        sep="",
    )

    comptime matmul_supported_format_nvidia = (
        a_type in (DType.float32, DType.bfloat16)
        and b_type in (DType.float32, DType.bfloat16)
        and c_type in (DType.float32, DType.bfloat16)
    )

    comptime amd_float8_dtypes = (
        DType.float8_e4m3fn,
        DType.float8_e5m2,
    ) if ctx.default_device_info == MI355X.gpu_info() else (
        DType.float8_e4m3fnuz,
        DType.float8_e5m2fnuz,
    )

    comptime matmul_supported_format_amd = (
        a_type in amd_float8_dtypes.concat((DType.float32, DType.bfloat16))
        and b_type == a_type
        and c_type in amd_float8_dtypes.concat((DType.float32, DType.bfloat16))
        and not has_amd_rdna_gpu_accelerator()
    )

    comptime matmul_supported_format = matmul_supported_format_amd if ctx.target.is_amd_gpu() else matmul_supported_format_nvidia

    # Helper for gemv_gpu dispatch — passes TileTensor directly.
    @inline(.always)
    def _gemv_dispatch() raises {imm}:
        comptime if has_epilogue_fn:
            gemv_gpu[transpose_b=transpose_b, pdl_level=PDLLevel.ON](
                c, a, b, epilogue_fn, ctx
            )
        elif has_compute_fn:
            gemv_gpu[transpose_b=transpose_b, pdl_level=PDLLevel.ON](
                c, a, b, compute_fn, ctx
            )
        else:
            gemv_gpu[transpose_b=transpose_b, pdl_level=PDLLevel.ON](
                c, a, b, ctx
            )

    # NOTE: k has to be a multiple of BK * num_stages. Hard coded this condition to 128 for now.
    # TODO: Need to find a better dispatch strategy.
    var h100_matmul_cond = (
        materialize[ctx.default_device_info == H100.gpu_info()]()
        and n % 8 == 0
        and a_type == .bfloat16
    )
    var amdgpu_matmul_cond = ctx.target.is_amd_gpu() and n % 4 == 0
    # `AMDMatmul` (bf16 with transpose_b on CDNA) zero-fills the columns past
    # K, so it takes any even K. An odd K would read the last element of the
    # last row as zero, because the buffer resource bound is dword-granular.
    # Every other AMD path still needs K % BK == 0 and K >= 2 * BK.
    var amd_k_ragged = (
        ctx.target.is_amd_gpu()
        and transpose_b
        and a_type == .bfloat16
        and k % 2 == 0
    )
    comptime amd_bk = _bk_base[a_type, True]() if ctx.target.is_amd_gpu() else 1
    var amd_k_cond = (
        k % amd_bk == 0 and k >= 2 * amd_bk
    ) if ctx.target.is_amd_gpu() else True

    var multi_gemm_cond = (
        (m > 1 or ctx.target.is_amd_gpu())
        and (n % 128 == 0 or h100_matmul_cond or amdgpu_matmul_cond)
        and (amd_k_ragged or (k % 32 == 0 and k >= 128 and amd_k_cond))
    )

    # Static shape queries from TileTensor. -1 means dynamic.
    # fmt: off
    comptime has_static_NK = (b.static_shape[0] > -1 and b.static_shape[1] > -1) \
                      and a.static_shape[1] > -1 \
                      and c.static_shape[1] > -1

    logger.info("Static shapes available: N=", b.static_shape[1] > -1, " K=", a.static_shape[1] > -1)
    # fmt: on

    # fp32 a/b are lossy on Apple (simdgroup MMA truncates to fp19), so gated
    # behind MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL.
    comptime apple_supported = (
        ctx.target.is_apple_gpu()
        and a_type == b_type
        and a_type in (DType.float16, DType.bfloat16, DType.float32)
        and c_type in (DType.float16, DType.bfloat16, DType.float32)
    )
    comptime if apple_supported:
        comptime f32_in = a_type == DType.float32
        # Single `in_type`: rebind B to A's dtype (equal under the guard).
        comptime BAsAType = TileTensor[
            a_type,
            type_of(b).LayoutType,
            type_of(b).origin,
            address_space=type_of(b).address_space,
            linear_idx_type=type_of(b).linear_idx_type,
            Engine=type_of(b).Engine,
        ]
        # Small-batch decode: the tiled GEMM below pads M to a 64-row tile and
        # reads the weight at ~2/3 of DRAM bandwidth there, while the
        # register-resident GEMV streams it at the ceiling.
        comptime if transpose_b and a_type in (DType.bfloat16, DType.float16):
            # Shape first: `compute_capability()` is a runtime query, and M == 1
            # decode reaches this line on every matmul.
            if (
                apple_gemv_small_batch_supported(m, k)
                and ctx.compute_capability() >= 5
            ):
                logger.info("Executing: Apple M5 small-batch GEMV kernel")
                enqueue_apple_gemv[
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                ](c, a, rebind[BAsAType](b), ctx, epilogue_fn, compute_fn)
                return
        if (
            # m > 1 (not m >= 64): the kernel already handles a partial M tile
            # (per-simdgroup `_bounded_load`/`_bounded_store` + the row_base>=M
            # early return), so 1 < m < 64 (concurrent-decode batch widths) is
            # correct here. Routing it off the naive per-row fallback onto this
            # co-batched GEMM is 6-27x faster at real Llama decode shapes
            # (microbench, M5 Max). m == 1 stays on the gemv path: a rank-1
            # update wastes the simdgroup MMA, so per-row gemv wins there.
            # The shape tests come first so m == 1 skips the ~2 us
            # `compute_capability()` query.
            m > 1
            and n >= 64
            and k >= 16
            and ctx.compute_capability() >= 5
            and (not f32_in or _apple_m5_allow_lossy_f32_matmul())
        ):
            logger.info("Executing: Apple M5 simdgroup-tiled MATMUL kernel")
            enqueue_apple_matmul[
                a_type,
                c_type=c_type,
                transpose_b=transpose_b,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                c,
                a,
                rebind[BAsAType](b),
                ctx,
                epilogue_fn=epilogue_fn,
                compute_fn=compute_fn,
            )
            return

        # 8x8 `simdgroup_matrix` GEMM:
        #   - M1-M4: the accelerated path for every supported dtype.
        #   - M5: fall-throughs from the above, mostly for precise f32.
        comptime if a_type in (
            DType.float16,
            DType.bfloat16,
            DType.float32,
        ):
            if (
                m > 1
                and n > 1
                and k >= 16
                and k % 16 == 0
                and (
                    ctx.compute_capability() < 5
                    or (f32_in and not _apple_m5_allow_lossy_f32_matmul())
                )
            ):
                logger.info("Executing: Apple GPU 8x8 simdgroup MATMUL kernel")
                enqueue_apple_matmul_8x8[
                    transpose_b=transpose_b,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                ](c, a, b, m, n, k, ctx, epilogue_fn, compute_fn)
                return

    @inline(.always)
    def _vendor_dispatch() raises {imm}:
        comptime if has_epilogue_fn:
            matmul_vendor[transpose_b=transpose_b](c, a, b, epilogue_fn, ctx)
        elif has_compute_fn:
            matmul_vendor[transpose_b=transpose_b](c, a, b, compute_fn, ctx)
        else:
            matmul_vendor[transpose_b=transpose_b](c, a, b, ctx)

    comptime if get_defined_bool["MODULE_USE_VENDOR_BLAS", False]():
        logger.info("Executing: Vendor BLAS")
        return _vendor_dispatch()

    comptime if ctx.target._has_blackwell_tcgen05():
        comptime if has_epilogue_fn:
            return matmul_dispatch_sm100[
                transpose_b=transpose_b,
                use_tf32=use_tf32,
                pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
            ](c, a, b, epilogue_fn, ctx)
        elif has_compute_fn:
            return matmul_dispatch_sm100[
                transpose_b=transpose_b,
                use_tf32=use_tf32,
                pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
            ](c, a, b, compute_fn, ctx)
        else:
            return matmul_dispatch_sm100[
                transpose_b=transpose_b,
                use_tf32=use_tf32,
                pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
                row_invariant=row_invariant,
            ](c, a, b, ctx)

    comptime if ctx.default_device_info == H100.gpu_info():
        var status = matmul_dispatch_sm90[
            c_type,
            a_type,
            b_type,
            transpose_b,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, ctx, epilogue_fn=epilogue_fn, compute_fn=compute_fn)

        if status:
            return

    comptime if (
        matmul_supported_format
        and has_accelerator()
        and not ctx.target.is_apple_gpu()
        and use_tensor_core
        and has_static_NK
        and not nvidia_no_tensor_cores
    ):
        if multi_gemm_cond:

            @inline(.always)
            def _multistage_gemm_runtime[
                config: MatmulConfig[a_type, b_type, c_type, transpose_b]
            ](
                runtime_config: MatmulConfig[
                    a_type, b_type, c_type, transpose_b
                ]
            ) raises {imm}:
                comptime if has_epilogue_fn:
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, runtime_config, epilogue_fn, ctx)
                elif has_compute_fn:
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, runtime_config, compute_fn, ctx)
                else:
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, runtime_config, ctx)

            @inline(.always)
            def _multistage_gemm[
                config: MatmulConfig[a_type, b_type, c_type, transpose_b]
            ]() raises {imm}:
                comptime if has_epilogue_fn:
                    comptime if config.num_k_partitions > 1:
                        return multistage_gemm[
                            transpose_b=transpose_b, config=config
                        ](c, a, b, config, epilogue_fn, ctx)
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, epilogue_fn, ctx)
                elif has_compute_fn:
                    comptime if config.num_k_partitions > 1:
                        return multistage_gemm[
                            transpose_b=transpose_b, config=config
                        ](c, a, b, config, compute_fn, ctx)
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, compute_fn, ctx)
                else:
                    comptime if config.num_k_partitions > 1:
                        return multistage_gemm[
                            transpose_b=transpose_b, config=config
                        ](c, a, b, config, ctx)
                    return multistage_gemm[
                        transpose_b=transpose_b, config=config
                    ](c, a, b, ctx)

            comptime static_N = c.static_shape[1]
            comptime static_K = a.static_shape[1]

            comptime if ctx.target.is_amd_gpu():

                @inline(.always)
                def kernel_helper[
                    block_m: Int,
                    block_n: Int,
                    *,
                    num_k_partitions: Int = 1,
                    num_pipeline_stages: Int = 1,
                ]() raises {imm}:
                    comptime config = MatmulConfig[
                        a_type, b_type, c_type, transpose_b
                    ](
                        block_tile_shape=(
                            block_m,
                            block_n,
                            _bk_base[a_type, True](),
                        ),
                        warp_tile_shape=(
                            block_m // 2,
                            block_n // 2,
                            _bk_base[a_type, True](),
                        ),
                        mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
                        num_pipeline_stages=num_pipeline_stages,
                        num_k_partitions=num_k_partitions,
                        pdl_level=pdl_level,
                    )
                    return _multistage_gemm[config]()

                # Narrow-K bf16 decode GEMM: the MoE exit projection
                # (N=7168, K=1216) runs 92 times per decode step. See
                # `_amd_k31_narrow_k` for the measured before/after and the
                # shapes it deliberately leaves alone. The win comes from
                # `block_k` 64 -> 128 and `block_n` 32 -> 16 -- half as many
                # K-loop tiles per CTA, twice as many CTAs -- not from the
                # stage count: `num_pipeline_stages` is inert under
                # `AMDMatmul`, whose single-buffer pipeline
                # (`build_default_matmul_schedule`) never reads it.
                comptime if (
                    transpose_b
                    and not has_epilogue_fn
                    and not has_compute_fn
                    and not get_defined_bool["AUTOTUNING_MODE", False]()
                    and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
                ):
                    var k31_narrow_k = _amd_k31_narrow_k[
                        c_type, a_type, b_type, static_N, static_K
                    ](m)
                    if k31_narrow_k:
                        comptime narrow_k_config = MatmulConfig[
                            a_type, b_type, c_type, transpose_b
                        ](
                            block_tile_shape=(16, 16, 128),
                            warp_tile_shape=(16, 16, 128),
                            num_pipeline_stages=4,
                        )
                        logger.info(
                            "Executing: AMD BM16 x BN16 narrow-K bf16 matmul"
                        )
                        return _multistage_gemm[narrow_k_config]()

                comptime if (
                    transpose_b
                    and _is_amd_small_m_gemv[
                        c_type, a_type, b_type, static_N, static_K
                    ]()
                ):
                    if _amd_small_m_gemv_route[
                        c_type, a_type, b_type, static_N, static_K
                    ](m)[0] and (m != 1 or not has_compute_fn):
                        comptime if has_epilogue_fn:
                            return gemv_gpu_dispatch[
                                transpose_b=True,
                                pdl_level=PDLLevel.OFF,
                                tile_m=1,
                            ](
                                GEMVAlgorithm.GemvSplitK,
                                c,
                                a,
                                b,
                                epilogue_fn,
                                ctx,
                            )
                        elif has_compute_fn:
                            return gemv_gpu_dispatch[
                                transpose_b=True,
                                pdl_level=PDLLevel.OFF,
                                tile_m=1,
                            ](
                                GEMVAlgorithm.GemvSplitK,
                                c,
                                a,
                                b,
                                compute_fn,
                                ctx,
                            )
                        else:
                            return gemv_gpu_dispatch[
                                transpose_b=True,
                                pdl_level=PDLLevel.OFF,
                                tile_m=1,
                            ](GEMVAlgorithm.GemvSplitK, c, a, b, ctx)

                if m == 1:
                    return _gemv_dispatch()

                # NOTE: this branch previously routed nine (N, K) shapes
                # to hipBLASLt via `matmul_vendor` for both BF16 and FP8
                # (the `vendor_blas_NK` / `vendor_blas_NK_m` tables
                # carrying TODO(KERN-2592)). A direct-kernel comparison
                # sweep on MI355X now shows:
                #   - BF16: dispatcher matches vendor within +/-1.8% on
                #     every shape and every M point. The vendor route
                #     was a no-op for BF16.
                #   - FP8 : 4 of the 9 shapes are dispatcher wins at
                #     every M (+7% to +90%); the other 4 had vendor
                #     winning small-M decode by 10..25%, but those
                #     shapes are not in any production model we ship
                #     today (Hippo/Kimi). The single overlap with a
                #     production model (N=2304 K=16384) is a dispatcher
                #     win at every routed M.
                # The vendor table is removed entirely. If a future
                # model needs a small-M wide-N FP8 cell (e.g. M=16
                # N=55296) we can reintroduce a narrow vendor route or
                # land a tile-tuned kernel for that regime.

                comptime if not transpose_b:
                    return kernel_helper[128, 128, num_pipeline_stages=2]()

                # FP8 / bf16 / fp16 transpose_b on MI355X: route to the
                # 4-wave kernel family in its bench-validated regime.
                # The 4-wave kernels' fixed BM/BN auto-pick (64 or 128)
                # outperforms the prior auto-tuned `multistage_gemm`
                # dispatch on small-to-medium square shapes (N=K up to
                # 8192) and on skinny-N shapes (N <= 4096 with large K).
                # At very large N=K (>= 16384) and at large M, the
                # existing auto-tuned generic block selection wins, so
                # we fall through to it.
                #
                # bf16 / fp16 reuse the FP8 M cutoffs as a first cut
                # (verified against `bench_amd_matmul` at bf16 N=K=8192:
                # split-K(4) beats ping_pong by ~4.5–5x at M ≤ 128 and
                # plain 4-wave wins M=256–1024 by 1.1–2.2x; M > 1024
                # falls through to ping_pong). The numerical thresholds
                # were tuned for FP8 and may want a kbench sweep for
                # bf16-specific tuning, but the directional behavior
                # ports cleanly.
                #
                # Routing inside the gate (derived from the kbench
                # autotune sweep in `tuning_table_mi355_fp8.yaml`,
                # covering Hippo Attn QKV (N=2304) and Kimi Attn out
                # (N=7168) over the production M sweep):
                #
                # Wide-N (4096 <= N <= 8192):
                #   m <=   64          -> amd_4wave_split_k_matmul[4]   BM=BN=64
                #     64 < m <=  128   -> amd_4wave_split_k_matmul[4]   BM=BN=128
                #    128 < m <=  256   -> amd_4wave_split_k_matmul[2]   BM=BN=128
                #    256 < m <= 1024   -> structured_4wave_matmul              BM=BN=128
                #          m >  1024   -> fall through (multistage's
                #                          ping_pong picks up at
                #                          M >= 600, N >= 4096)
                #
                # Skinny-N (N < 4096, e.g. N=2304 K=16384):
                #   m <=  128          -> amd_4wave_split_k_matmul[4]   BM=BN=64
                #    128 < m <=  256   -> amd_4wave_split_k_matmul[4]   BM=BN=128
                #    256 < m <= 2048   -> amd_4wave_split_k_matmul[2]   BM=BN=128
                #          m >  2048   -> fall through
                #
                # Gates:
                #   - 1024 <= static_N <= 8192: lower bound keeps
                #     dispatch off pathologically-narrow N; upper
                #     bound excludes N=K=16384+ where the auto-tuned
                #     dispatch's deeper-tile configs win.
                #   - static_K >= 4096: avoids a 4-wave kernel
                #     pathology at skinny-K (K < 4096) where the
                #     non-split 4-wave can collapse to <100 TFLOPS
                #     on certain (N, K, M) combos.
                #   - static_K % 1024 == 0: required by split-K(4)
                #     since K_per_split = K/4 must be a multiple of
                #     2*BK = 256; production K values are all
                #     1024-aligned.
                comptime _4wave_dtype_ok = (
                    a_type.is_float8()
                    or a_type == .bfloat16
                    or a_type == .float16
                )
                comptime if (
                    _4wave_dtype_ok
                    and transpose_b
                    and ctx.default_device_info == MI355X.gpu_info()
                ):

                    @inline(.always)
                    def _launch_4wave_split_k[
                        num_splits: Int,
                        *,
                        block_m: Int = 0,
                        block_n: Int = 0,
                        block_k: Int = 0,
                        swizzle: Bool = True,
                    ]() raises {imm}:
                        var workspace = SplitKWorkspace[num_splits](
                            ctx, m * static_N
                        )
                        comptime if has_epilogue_fn:
                            amd_4wave_split_k_matmul[
                                num_splits=num_splits,
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, epilogue_fn, ctx, workspace=workspace)
                        elif has_compute_fn:
                            amd_4wave_split_k_matmul[
                                num_splits=num_splits,
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, compute_fn, ctx, workspace=workspace)
                        else:
                            amd_4wave_split_k_matmul[
                                num_splits=num_splits,
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, ctx, workspace=workspace)
                        _ = workspace^

                    @inline(.always)
                    def _launch_4wave[
                        *,
                        block_m: Int = 0,
                        block_n: Int = 0,
                        block_k: Int = 0,
                        swizzle: Bool = True,
                    ]() raises {imm}:
                        comptime if has_epilogue_fn:
                            structured_4wave_matmul[
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, epilogue_fn, ctx)
                        elif has_compute_fn:
                            structured_4wave_matmul[
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, compute_fn, ctx)
                        else:
                            structured_4wave_matmul[
                                enable_swizzle=swizzle,
                                block_m_override=block_m,
                                block_n_override=block_n,
                                block_k_override=block_k,
                            ](a, b, c, ctx)

                    # K3.1's merged MoE entry writes fp32, so the bf16-output
                    # bands above pass it over. A call carrying an epilogue
                    # or a compute closure keeps the 4-wave arm's
                    # closure-aware launch. `_amd_k31_merged_entry_f32_tile`
                    # holds the selector and its measured band.
                    # Autotuning builds keep authority over the launch.
                    comptime if (
                        a_type == .bfloat16
                        and b_type == .bfloat16
                        and c_type == .float32
                        and not has_epilogue_fn
                        and not has_compute_fn
                        and static_N == 6016
                        and static_K == 7168
                        and not get_defined_bool["AUTOTUNING_MODE", False]()
                        and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
                    ):
                        if (
                            _amd_k31_merged_entry_f32_tile[
                                c_type, a_type, b_type, static_N, static_K
                            ](m)
                            == 1
                        ):
                            comptime config = _amd_k31_warpk_tile_config[
                                a_type, b_type, c_type, transpose_b, pdl_level
                            ]()
                            logger.info(
                                "Executing: AMD K3.1 merged MoE entry fp32"
                                " 16x32x128 multistage matmul"
                            )
                            _multistage_gemm[config]()
                            return

                    # Decode bf16 tiles: at decode M the AMDMatmul small-M
                    # arms stage one 256-element K chunk per iteration
                    # (block K 64 x 4 warp-K partitions), which leaves too few
                    # bytes in flight to saturate HBM when the launch is one
                    # weight stream. Doubling the chunk to 512 elements
                    # (block K 128 x 4 partitions; `AMDMatmul` is
                    # single-buffered, so `num_pipeline_stages` is inert)
                    # measured 5-15% faster on the four K3.1 decode families,
                    # over the bounded M band (M >= 6) each one was measured
                    # at; see `_amd_k31_decode_warpk_tile` for the per-shape
                    # table and the per-family bound.
                    comptime if (
                        a_type == .bfloat16
                        and b_type == .bfloat16
                        and c_type == .bfloat16
                        and not get_defined_bool["AUTOTUNING_MODE", False]()
                        and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
                    ):
                        if _amd_k31_decode_warpk_tile[
                            c_type, a_type, b_type, static_N, static_K
                        ](m):
                            comptime config = _amd_k31_warpk_tile_config[
                                a_type, b_type, c_type, transpose_b, pdl_level
                            ]()
                            logger.info(
                                "Executing: AMD bf16 decode BM16 x BN32"
                                " x BK128 (4 warp-K partitions) matmul"
                            )
                            _multistage_gemm[config]()
                            return

                    # Small-M bf16 bands: one unsplit BM16
                    # `AMDMatmul` launch replaces the split-K + reduce arm
                    # (4096 <= N < 8192, K >= 4096) or the auto-scored tile
                    # (N > 8192, or N = 7168 with K < 4096) in the measured
                    # bands. N = 8192 is excluded: the 4-wave split-K arm
                    # covers it and the band was never measured against it.
                    # `_amd_bm16_small_m_block_n` is the single source of
                    # truth for the band table; `test_matmul_dispatching_amd`
                    # asserts its edges. The comptime shape gate keeps the
                    # two band configs from instantiating for shapes that
                    # can never route. Autotuning builds keep authority
                    # over the launch, so the band steps aside there:
                    # `TUNE_4WAVE_KERNEL` and `AUTOTUNING_MODE` sweeps
                    # would otherwise measure this arm instead of the
                    # kernel they ask for.
                    comptime if (
                        a_type == .bfloat16
                        and b_type == .bfloat16
                        and c_type == .bfloat16
                        and 4096 <= static_N < 16384
                        and not get_defined_bool["AUTOTUNING_MODE", False]()
                        and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
                        and (
                            (static_K >= 4096 and static_K % 1024 == 0)
                            or static_N == 7168
                        )
                    ):
                        var bm16_block_n = _amd_bm16_small_m_block_n[
                            c_type, a_type, b_type, static_N, static_K
                        ](m)
                        if bm16_block_n == 16:
                            comptime config = (
                                _amdgpu_matmul_config_from_block_shape[
                                    c_type,
                                    a_type,
                                    b_type,
                                    transpose_b,
                                    static_K,
                                    pdl_level,
                                ]((16, 16))
                            )
                            logger.info(
                                "Executing: AMD BM16 x BN16 small-M bf16 matmul"
                            )
                            return _multistage_gemm[config]()
                        elif bm16_block_n == 32:
                            comptime config = (
                                _amdgpu_matmul_config_from_block_shape[
                                    c_type,
                                    a_type,
                                    b_type,
                                    transpose_b,
                                    static_K,
                                    pdl_level,
                                ]((16, 32))
                            )
                            logger.info(
                                "Executing: AMD BM16 x BN32 small-M bf16 matmul"
                            )
                            return _multistage_gemm[config]()

                    # Measured decode tiles for the two K3.1 shapes the
                    # wave-count scorer mis-picks: the 7168x1536 `o_proj`
                    # and the 8448x7168 dense-MLP gate+up. See
                    # `_amd_k31_small_m_tile` for the per-M table and the
                    # measured before/after. Every other shape and M keeps
                    # the auto-scored block shape; autotuning builds keep
                    # authority over the launch.
                    comptime if (
                        not get_defined_bool["AUTOTUNING_MODE", False]()
                        and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
                    ):
                        var k31_tile = _amd_k31_small_m_tile[
                            c_type, a_type, b_type, static_N, static_K
                        ](m)
                        match k31_tile:
                            case 1:
                                comptime config = (
                                    _amdgpu_matmul_config_from_block_shape[
                                        c_type,
                                        a_type,
                                        b_type,
                                        transpose_b,
                                        static_K,
                                        pdl_level,
                                    ]((16, 64))
                                )
                                logger.info(
                                    "Executing: AMD bf16 7168x1536 o_proj"
                                    " BM16 x BN64 matmul"
                                )
                                return _multistage_gemm[config]()
                            case 2:
                                comptime config = (
                                    _amdgpu_matmul_config_from_block_shape[
                                        c_type,
                                        a_type,
                                        b_type,
                                        transpose_b,
                                        static_K,
                                        pdl_level,
                                    ]((64, 64))
                                )
                                logger.info(
                                    "Executing: AMD bf16 7168x1536 o_proj"
                                    " BM64 x BN64 matmul"
                                )
                                return _multistage_gemm[config]()
                            case 3:
                                comptime config = (
                                    _amdgpu_matmul_config_from_block_shape[
                                        c_type,
                                        a_type,
                                        b_type,
                                        transpose_b,
                                        static_K,
                                        pdl_level,
                                    ]((64, 128))
                                )
                                logger.info(
                                    "Executing: AMD bf16 7168x1536 o_proj"
                                    " BM64 x BN128 matmul"
                                )
                                return _multistage_gemm[config]()
                            case _:
                                pass

                        # `comptime if`, not `if`: the split-K launcher
                        # asserts K / num_splits % (2 * BK) == 0, which the
                        # 7168x1536 o_proj shape (K = 1536) fails, and that
                        # BK is a multiple of the 128-wide FP8 MMA K, which
                        # rules out the BK = 64 arm for FP8 inputs. Mojo
                        # type-checks every branch of a runtime `if`, so both
                        # gates have to be comptime.
                        comptime if (
                            a_type == .bfloat16 and static_K % 1024 == 0
                        ):
                            match k31_tile:
                                case 4:
                                    logger.info(
                                        "Executing: AMD 4-wave + split-K(4)"
                                        " bf16 dense-MLP matmul (BM=BN=64)"
                                    )
                                    return _launch_4wave_split_k[
                                        4, block_m=64, block_n=64
                                    ]()
                                case 5:
                                    logger.info(
                                        "Executing: AMD 4-wave + split-K(2)"
                                        " bf16 dense-MLP matmul (BM=BN=128)"
                                    )
                                    return _launch_4wave_split_k[
                                        2, block_m=128, block_n=128
                                    ]()
                                case 6:
                                    logger.info(
                                        "Executing: AMD 4-wave + split-K(4)"
                                        " bf16 dense-MLP matmul (BM=BN=128,"
                                        " BK=64)"
                                    )
                                    return _launch_4wave_split_k[
                                        4, block_m=128, block_n=128, block_k=64
                                    ]()
                                case _:
                                    pass

                    comptime if (
                        static_N >= 1024
                        and static_N <= 8192
                        and static_K >= 4096
                        and static_K % 1024 == 0
                    ):
                        # Autotune entry point. When `AUTOTUNING_MODE=True`
                        # AND `TUNE_4WAVE_KERNEL` is set (1=split-K(4),
                        # 2=split-K(2), 3=non-split 4-wave), bypass the
                        # closed-form M cutoffs below and dispatch to the
                        # exact kernel + (BM, BN) the autotune driver
                        # picked. `TUNE_4WAVE_KERNEL=0` (default) keeps
                        # the closed-form heuristic.
                        #
                        # All dtypes (FP8 + bf16/fp16) route through the
                        # unified schedule-driven body via
                        # `structured_4wave_matmul`. TUNE_4WAVE_BK
                        # selects BK (32/64/128 for
                        # bf16/fp16, 128 for FP8 — the FP8 kernel
                        # asserts).
                        comptime _tune_4wave = get_defined_int[
                            "TUNE_4WAVE_KERNEL", 0
                        ]()
                        comptime if _tune_4wave != 0:
                            comptime _tune_bm = get_defined_int[
                                "TUNE_4WAVE_BM", 0
                            ]()
                            comptime _tune_bn = get_defined_int[
                                "TUNE_4WAVE_BN", 0
                            ]()
                            comptime _tune_bk = get_defined_int[
                                "TUNE_4WAVE_BK", 0
                            ]()
                            comptime _tune_swizzle = get_defined_bool[
                                "TUNE_4WAVE_SWIZZLE", True
                            ]()
                            comptime _dtype_str = (
                                "FP8" if a_type.is_float8() else "bf16/fp16"
                            )
                            comptime if _tune_4wave == 1:
                                logger.info(
                                    "Autotune: AMD 4-wave + split-K(4) ",
                                    _dtype_str,
                                    " matmul",
                                )
                                return _launch_4wave_split_k[
                                    4,
                                    block_m=_tune_bm,
                                    block_n=_tune_bn,
                                    block_k=_tune_bk,
                                    swizzle=_tune_swizzle,
                                ]()
                            elif _tune_4wave == 2:
                                logger.info(
                                    "Autotune: AMD 4-wave + split-K(2) ",
                                    _dtype_str,
                                    " matmul",
                                )
                                return _launch_4wave_split_k[
                                    2,
                                    block_m=_tune_bm,
                                    block_n=_tune_bn,
                                    block_k=_tune_bk,
                                    swizzle=_tune_swizzle,
                                ]()
                            else:
                                # All dtypes go through the
                                # schedule-driven body via the unified
                                # `structured_4wave_matmul` entry point.
                                logger.info(
                                    "Autotune: AMD 4-wave (no split-K) ",
                                    _dtype_str,
                                    " matmul",
                                )
                                return _launch_4wave[
                                    block_m=_tune_bm,
                                    block_n=_tune_bn,
                                    block_k=_tune_bk,
                                    swizzle=_tune_swizzle,
                                ]()

                        # The cutoffs and tile shapes below come from the
                        # `tuning_table_mi355_fp8.yaml` autotune sweep on
                        # Hippo Attn QKV (N=2304) and Kimi Attn out
                        # (N=7168). The previous closed-form clamped the
                        # launcher's BM/BN auto-pick to 64x64 for M <=
                        # 512, which left up to +57% on the table at
                        # wide-N M=512 (autotune picks BM=BN=128 there).
                        # The kernel boundaries also shifted: wide-N
                        # split-K(2) only wins at M=129..256, 4-wave
                        # widens to M=257..1024, and skinny-N collapses
                        # 4-wave into split-K(2) all the way to M=2048.
                        #
                        # Wide-N (4096 <= N <= 8192):
                        #   M <=   64           -> split-K(4) 64x64
                        #     64 < M <= 128     -> split-K(4) 128x128
                        #    128 < M <= 256     -> split-K(2) 128x128
                        #    256 < M <= 1024    -> 4-wave     128x128
                        #          M >  1024    -> fall through
                        #
                        # Skinny-N (N < 4096):
                        #   M <=  128           -> split-K(4) 64x64
                        #    128 < M <= 256     -> split-K(4) 128x128
                        #    256 < M <= 2048    -> split-K(2) 128x128
                        #          M >  2048    -> fall through
                        comptime is_skinny_n = static_N < 4096
                        comptime sk4_64_max = 128 if is_skinny_n else 64
                        comptime sk4_128_max = 256 if is_skinny_n else 128
                        comptime sk2_128_max = 2048 if is_skinny_n else 256
                        comptime fwave_max = 0 if is_skinny_n else 1024
                        if m <= sk4_64_max:
                            # FP8 always wants split-K(4) here. bf16/fp16
                            # splits by shape: skinny-N wants split-K(4)
                            # (autotune: +24.5% at M=64 N=2304 K=16384);
                            # wide-N wants split-K(2) (autotune: +4.8%
                            # at M=64 N=K=8192) because bf16's higher
                            # arithmetic intensity makes split-K(4)
                            # over-split the K-dim at wide N. At decode
                            # M <= 16 that intensity is gone and wide-N
                            # bf16 wants split-K(4) too (-11% at M=2..3
                            # N=6416 K=4096, GLM-5.3-Flash's fused KDA
                            # input projection, MI355X); the BM16 band
                            # above takes over at 4 <= M <= 16 for the N
                            # it measured.
                            comptime if a_type.is_float8() or is_skinny_n:
                                logger.info(
                                    "Executing: AMD 4-wave + split-K(4) matmul"
                                )
                                return _launch_4wave_split_k[4]()
                            if m <= 16:
                                logger.info(
                                    "Executing: AMD 4-wave + split-K(4) matmul"
                                )
                                return _launch_4wave_split_k[4]()
                            else:
                                logger.info(
                                    "Executing: AMD 4-wave + split-K(2) matmul"
                                )
                                return _launch_4wave_split_k[2]()
                        elif m <= sk4_128_max:
                            logger.info(
                                "Executing: AMD 4-wave + split-K(4) FP8"
                                " matmul (BM=BN=128)"
                            )
                            return _launch_4wave_split_k[
                                4, block_m=128, block_n=128
                            ]()
                        elif m <= sk2_128_max:
                            # FP8 always picks split-K(2) BK=128 here.
                            # bf16/fp16 skinny-N at M > 512 prefers
                            # split-K(4) BK=64 (autotune: +7% at
                            # M=1024 and +5% at M=2048 over split-K(2);
                            # at M=512 split-K(2) still wins). Wide-N
                            # uses the same split-K(2) as FP8.
                            comptime _bf16_skinny_high_m = (
                                not a_type.is_float8() and is_skinny_n
                            )
                            # `comptime if` is required here, not just
                            # `if`: `block_k_override=64` fails the
                            # split-K launcher's `BK % MMA_K == 0`
                            # constraint when MMA_K=128 (FP8). Without
                            # the comptime gate, Mojo eagerly
                            # type-checks the body for the FP8
                            # instantiation and CI fails.
                            comptime if _bf16_skinny_high_m:
                                if m > 512:
                                    logger.info(
                                        "Executing: AMD 4-wave +"
                                        " split-K(4) bf16/fp16"
                                        " skinny-N (BM=BN=128, BK=64)"
                                    )
                                    return _launch_4wave_split_k[
                                        4, block_m=128, block_n=128, block_k=64
                                    ]()
                            logger.info(
                                "Executing: AMD 4-wave + split-K(2)"
                                " matmul (BM=BN=128)"
                            )
                            return _launch_4wave_split_k[
                                2, block_m=128, block_n=128
                            ]()
                        elif m <= fwave_max:
                            # All dtypes go through the schedule-driven
                            # body via `structured_4wave_matmul`. FP8
                            # uses BK=128 unconditionally (the only
                            # value `block_k_override` accepts for FP8).
                            # bf16/fp16: BK=128 wins M ≤ ~768; above
                            # that BK=128 register-pressure-limits ILP
                            # and BK=64 takes over.
                            comptime if a_type.is_float8():
                                logger.info(
                                    "Executing: AMD 4-wave FP8 matmul"
                                    " (BM=BN=128)"
                                )
                                return _launch_4wave[block_m=128, block_n=128]()
                            else:
                                if m <= 768:
                                    logger.info(
                                        "Executing: AMD 4-wave"
                                        " matmul (BM=BN=128, BK=128)"
                                    )
                                    return _launch_4wave[
                                        block_m=128, block_n=128
                                    ]()
                                else:
                                    logger.info(
                                        "Executing: AMD 4-wave"
                                        " matmul (BM=BN=128, BK=64)"
                                    )
                                    return _launch_4wave[
                                        block_m=128, block_n=128, block_k=64
                                    ]()
                        # else: fall through to existing dispatch.

                comptime if get_defined_bool["AUTOTUNING_MODE", False]():
                    comptime block_m = get_defined_int["TUNE_BM", 128]()
                    comptime block_n = get_defined_int["TUNE_BN", 128]()
                    comptime block_k = get_defined_int[
                        "TUNE_BK", _bk_base[a_type, True]()
                    ]()
                    comptime num_k_partitions = get_defined_int[
                        "TUNE_NUM_K_PARTITIONS", 1
                    ]()
                    comptime config = MatmulConfig[
                        a_type, b_type, c_type, transpose_b
                    ](
                        block_tile_shape=(block_m, block_n, block_k),
                        warp_tile_shape=(block_m // 2, block_n // 2, block_k),
                        mma_shape=_amdgpu_get_mma_shape[a_type, transpose_b](),
                        num_pipeline_stages=1,
                        num_k_partitions=num_k_partitions,
                        pdl_level=pdl_level,
                    )
                    return _multistage_gemm[config]()

                # Shape-specific FP8 configs for small M (128-256).
                # These match hipBLASLt's tile choices which use deeper K
                # tiles and adapted block shapes for better per-block
                # throughput at low CU occupancy.
                # Format: Index(N, K, BM, BN, BK)
                # Small-M FP8 dispatch (M=128-256): use autotuned block
                # shapes that outperform the generic auto-tuner.
                # Derived from sweep over BM/BN/BK on MI355X.
                comptime if a_type.is_float8() and transpose_b:
                    if m >= 128 and m <= 256:

                        @inline(.always)
                        def _small_m_gemm[
                            _bm: Int, _bn: Int, _bk: Int
                        ]() raises {imm}:
                            comptime config = MatmulConfig[
                                a_type, b_type, c_type, transpose_b
                            ](
                                block_tile_shape=(_bm, _bn, _bk),
                                warp_tile_shape=(_bm // 2, _bn // 2, _bk),
                                mma_shape=_amdgpu_get_mma_shape[
                                    a_type, transpose_b
                                ](),
                                num_pipeline_stages=1,
                                pdl_level=pdl_level,
                            )
                            return _multistage_gemm[config]()

                        comptime if static_N < 4096:
                            # Narrow N (e.g. N=2304): deep BK=512,
                            # square blocks for balanced compute.
                            # Guard: K must be >= BK to avoid OOB reads.
                            if k >= 512:
                                if m <= 160:
                                    return _small_m_gemm[32, 64, 512]()
                                else:
                                    return _small_m_gemm[64, 64, 512]()
                        else:
                            if m <= 150:
                                # Small M with wide N: BM=64 for
                                # occupancy, BN=128 for N-coverage
                                if k >= 256:
                                    return _small_m_gemm[64, 128, 256]()
                            else:
                                # Larger M (200-256): square 128x128
                                # tiles with BK=256
                                if k >= 256:
                                    return _small_m_gemm[128, 128, 256]()

                # Skinny-deep fp32 (MoE router gate: N=128, K=6144; the
                # GLM-5.3-Flash indexer's weights_proj: N=32, K=4096) leaves
                # the machine idle, so split the K reduction. On gfx950 up to
                # M=64 the unsplit tiles still launch only a handful of CTAs
                # (6 at M=48, N=32: 19 us against 9 us split on MI355X), and
                # past it the MI355X sweep of the router gate keeps splitting
                # (13-15 us instead of 45 us at 64-256 rows, 61 us instead of
                # 117 us at 2048); other AMD targets were never measured past
                # M=32 and keep that reach. Config is built directly because
                # kernel_helper's warp=block//2 degenerates at BM=16.
                comptime if (
                    a_type == .float32
                    and transpose_b
                    and static_N <= 256
                    and static_K >= 2048
                    and static_K % (16 * 64) == 0
                ):

                    @inline(.always)
                    def _split_k_gemm[
                        block_m: Int, num_k_partitions: Int
                    ]() raises {imm}:
                        comptime config = MatmulConfig[
                            a_type, b_type, c_type, transpose_b
                        ](
                            block_tile_shape=(block_m, 16, 64),
                            warp_tile_shape=(block_m, 16, 64),
                            mma_shape=_amdgpu_get_mma_shape[
                                a_type, transpose_b
                            ](),
                            num_pipeline_stages=1,
                            num_k_partitions=num_k_partitions,
                            pdl_level=pdl_level,
                        )
                        return _multistage_gemm[config]()

                    comptime split_k_max_m = (
                        64 if _accelerator_arch() == "amdgpu:gfx950" else 32
                    )
                    if m > 1 and m <= split_k_max_m:
                        return _split_k_gemm[16, 16]()
                    comptime if _accelerator_arch() == "amdgpu:gfx950":
                        if m > split_k_max_m and m <= 256:
                            return _split_k_gemm[16, 8]()
                        elif m > 256 and m <= 512:
                            return _split_k_gemm[16, 4]()
                        elif m > 512:
                            return _split_k_gemm[32, 4]()

                comptime sm_count = ctx.default_device_info.sm_count
                comptime block_shape_list = _amdgpu_matmul_build_block_shape_list[
                    static_N
                ]()

                # Auto-tune block shape selection: Find the configuration that minimizes
                # SM idle time by scoring how evenly work distributes across all SMs.
                # Lower score = better load balance (fewer idle SMs in the last wave).
                var best_idx = 0
                var best_score = Int.max

                comptime for i in range(len(block_shape_list)):
                    comptime block_shape = block_shape_list[i]
                    comptime block_m = block_shape[0]
                    comptime block_n = block_shape[1]
                    comptime n_blocks = ceildiv(static_N, block_n)

                    var m_blocks = ceildiv(m, block_m)
                    var total_blocks = m_blocks * n_blocks
                    var batch, extra = divmod(total_blocks - 1, sm_count)
                    var score = batch * sm_count + (sm_count - extra - 1)

                    if score < best_score:
                        best_idx = i
                        best_score = score

                comptime for i in range(len(block_shape_list)):
                    if best_idx == i:
                        comptime config = _amdgpu_matmul_config_from_block_shape[
                            c_type,
                            a_type,
                            b_type,
                            transpose_b,
                            static_K,
                            pdl_level,
                        ](
                            block_shape_list[i]
                        )
                        return _multistage_gemm[config]()

                return kernel_helper[128, 128]()

            else:
                comptime if (
                    a_type == b_type
                    and a_type.is_half_float()
                    and ctx.default_device_info == A100.gpu_info()
                    and transpose_b
                ):
                    comptime Ms: List[Int32] = [
                        16,
                        32,
                        64,
                        128,
                        256,
                        512,
                        768,
                        1024,
                        2048,
                        4096,
                    ]
                    try:
                        comptime for M in Ms:
                            if M <= Int32(m):
                                comptime key = String(
                                    M, "_", static_N, "_", static_K
                                )
                                comptime curr_config = create_matmul_configs_ampere[
                                    key, a_type, b_type, c_type, transpose_b
                                ]()
                                if curr_config.num_pipeline_stages == 0:
                                    raise Error("no match for the triple")
                                return _multistage_gemm[curr_config]()
                        raise "no match for the triple"
                    except:
                        pass

                comptime kernels = MatmulKernels[
                    a_type, b_type, c_type, transpose_b
                ]()

                var best_config = select_config[
                    a_type, b_type, c_type, transpose_b
                ](m, n, k, ctx)

                if best_config == kernels.ampere_256x64_4:
                    _multistage_gemm_runtime[kernels.ampere_256x64_4](
                        best_config
                    )

                elif best_config == kernels.ampere_256x128_3:
                    _multistage_gemm_runtime[kernels.ampere_256x128_3](
                        best_config
                    )

                else:  # Default kernel 128x128_4
                    _multistage_gemm_runtime[kernels.ampere_128x128_4](
                        best_config
                    )
                return

    comptime if not a_type.is_float8():
        if n == 1 or m == 1:
            _gemv_dispatch()
            return

    comptime vendor_blas_fallback_dtypes = (
        DType.float32,
        DType.float16,
        DType.bfloat16,
    )

    comptime if (
        a_type in vendor_blas_fallback_dtypes
        and b_type in vendor_blas_fallback_dtypes
        and c_type in vendor_blas_fallback_dtypes
        and not ctx.target.is_apple_gpu()
        and not has_amd_rdna_gpu_accelerator()
        # `MODULAR_DISABLE_VENDOR_FALLBACK=1` disables this, but it is a
        # kernel-compile define rather than an environment read: pass
        # `-D MODULAR_DISABLE_VENDOR_FALLBACK=1` to `mojo`, or set the variable
        # in the environment of `max serve`, which forwards it in
        # `PipelineConfig.configure_session`. Serve also forces it on for HIP +
        # device graph capture, because `hipblasLtCreate` issues a legacy-stream
        # `hipMemset` and `exit(1)`s when it fails, which a capture region makes
        # certain.
        and not _vendor_blas_fallback_disabled()
    ):
        logger.info("Executing: vendor BLAS fallback")
        try:
            return _vendor_dispatch()
        except:
            # Fallback to the naive kernel.
            logger.warning("Vendor BLAS failed")

    comptime if has_amd_rdna_gpu_accelerator() and a_type in (
        DType.float16,
        DType.bfloat16,
    ):

        @inline(.always)
        def _enqueue_rdna_kernel[
            BLOCK_K: Int,
            BLOCK_M: Int,
            BLOCK_N: Int,
            WARPS_M: Int,
            WARPS_N: Int,
            WARP_TILE_M: Int,
            WARP_TILE_N: Int,
        ]() raises {imm}:
            comptime NUM_WARPS = WARPS_M * WARPS_N
            comptime warp_size = ctx.default_device_info.warp_size
            comptime if has_epilogue_fn:
                comptime rdna_kernel = gemm_kernel_rdna_epilogue_fn[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    type_of(c).Engine,
                    type_of(a).Engine,
                    type_of(b).Engine,
                    EpilogueFnType,
                    transpose_b,
                    BLOCK_K=BLOCK_K,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    WARPS_M=WARPS_M,
                    WARPS_N=WARPS_N,
                    WARP_TILE_M=WARP_TILE_M,
                    WARP_TILE_N=WARP_TILE_N,
                ]
                ctx.enqueue_function[rdna_kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=(ceildiv(n, BLOCK_N), ceildiv(m, BLOCK_M)),
                        block_dim=(NUM_WARPS * warp_size,),
                    ),
                    host_args=(epilogue_fn,),
                )
            elif has_compute_fn:
                comptime rdna_kernel = gemm_kernel_rdna_compute_fn[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    type_of(c).Engine,
                    type_of(a).Engine,
                    type_of(b).Engine,
                    ComputeFnType,
                    transpose_b,
                    BLOCK_K=BLOCK_K,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    WARPS_M=WARPS_M,
                    WARPS_N=WARPS_N,
                    WARP_TILE_M=WARP_TILE_M,
                    WARP_TILE_N=WARP_TILE_N,
                ]
                ctx.enqueue_function[rdna_kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=(ceildiv(n, BLOCK_N), ceildiv(m, BLOCK_M)),
                        block_dim=(NUM_WARPS * warp_size,),
                    ),
                    host_args=(compute_fn,),
                )
            else:
                comptime rdna_kernel = gemm_kernel_rdna[
                    c_type,
                    a_type,
                    b_type,
                    type_of(c).LayoutType,
                    type_of(a).LayoutType,
                    type_of(b).LayoutType,
                    type_of(c).Engine,
                    type_of(a).Engine,
                    type_of(b).Engine,
                    transpose_b,
                    BLOCK_K=BLOCK_K,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    WARPS_M=WARPS_M,
                    WARPS_N=WARPS_N,
                    WARP_TILE_M=WARP_TILE_M,
                    WARP_TILE_N=WARP_TILE_N,
                ]
                ctx.enqueue_function[rdna_kernel](
                    c,
                    a,
                    b,
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=(ceildiv(n, BLOCK_N), ceildiv(m, BLOCK_M)),
                        block_dim=(NUM_WARPS * warp_size,),
                    ),
                )

        # Large transpose_b shapes with BK=64. Two A+B tiles don't fit LDS at
        # this size, so the kernel uses its single-buffer register-staged
        # pipeline (which needs coalesced/transpose_b loads).
        comptime if transpose_b:
            if m >= 128 and n >= 128 and k >= 64 and k % 64 == 0:
                logger.info(
                    "Executing: RDNA WMMA MATMUL kernel (128x128, BK=64)"
                )
                _enqueue_rdna_kernel[
                    BLOCK_K=64,
                    BLOCK_M=128,
                    BLOCK_N=128,
                    WARPS_M=4,
                    WARPS_N=2,
                    WARP_TILE_M=2,
                    WARP_TILE_N=4,
                ]()
                return

        # Large shapes with BK=32: doubles compute per load, halves iterations.
        if m >= 128 and n >= 128 and k >= 32 and k % 32 == 0:
            logger.info("Executing: RDNA WMMA MATMUL kernel (128x128, BK=32)")
            _enqueue_rdna_kernel[
                BLOCK_K=32,
                BLOCK_M=128,
                BLOCK_N=128,
                WARPS_M=8,
                WARPS_N=2,
                WARP_TILE_M=1,
                WARP_TILE_N=4,
            ]()
            return

        # Large shapes with BK=16: fallback for K not divisible by 32.
        if m >= 128 and n >= 128 and k >= 16 and k % 16 == 0:
            logger.info("Executing: RDNA WMMA MATMUL kernel (128x128, BK=16)")
            _enqueue_rdna_kernel[
                BLOCK_K=16,
                BLOCK_M=128,
                BLOCK_N=128,
                WARPS_M=8,
                WARPS_N=2,
                WARP_TILE_M=1,
                WARP_TILE_N=4,
            ]()
            return

        # Moderate shapes: 64x64 tile, 4 warps (2x2), warp_tile 2x2, BK=16.
        if m > 1 and n > 1 and k >= 16 and k % 16 == 0:
            logger.info("Executing: RDNA WMMA MATMUL kernel (64x64)")
            _enqueue_rdna_kernel[
                BLOCK_K=16,
                BLOCK_M=64,
                BLOCK_N=64,
                WARPS_M=2,
                WARPS_N=2,
                WARP_TILE_M=2,
                WARP_TILE_N=2,
            ]()
            return

    comptime if _portable_gemm_enabled[ctx.target]():
        if _prefer_portable_gemm[ctx.target, has_epilogue_fn=has_epilogue_fn](
            c, a, b
        ):
            logger.info("Executing: Portable MATMUL kernel")
            enqueue_portable_gemm[
                transpose_b=transpose_b,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)
            return

    logger.info("Executing: Naive MATMUL kernel")
    enqueue_matmul_kernel_naive[
        transpose_b=transpose_b,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ](c, a, b, epilogue_fn, compute_fn, ctx)


@inline(.always)
def split_k_reduce(
    c: TileTensor[mut=True, ...],
    work_space: TileTensor[mut=False, ...],
    ctx: DeviceContext,
) raises:
    """Reduces a split-K workspace into the output tensor by summing across K partitions.

    Loads each `(m, n)` element from every partition in `work_space`, accumulates
    them, and stores the result into `c`.

    Args:
        c: Output tile of shape `(M, N)` that receives the reduced sum.
        work_space: Read-only tile of shape `(num_partitions, M, N)`
            holding the per-partition partial sums to be reduced.
        ctx: Device context used to launch the reduction kernel.
    """
    _split_k_reduce_impl[has_epilogue_fn=False, has_compute_fn=False](
        c, work_space, no_epilogue_fn, no_compute_fn, ctx
    )


@inline(.always)
def split_k_reduce[
    EpilogueFnType: ElementwiseEpilogueFn, //
](
    c: TileTensor[mut=True, ...],
    work_space: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Reduces a split-K workspace by summing across K partitions and hands
    each reduced output to `epilogue_fn`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).

    Args:
        c: Output tile of shape `(M, N)`. Only its shape is read;
            `epilogue_fn` stores the result.
        work_space: Read-only tile of shape `(num_partitions, M, N)`
            holding the per-partition partial sums to be reduced.
        epilogue_fn: Stores each reduced output.
        ctx: Device context used to launch the reduction kernel.
    """
    _split_k_reduce_impl[has_epilogue_fn=True, has_compute_fn=False](
        c, work_space, epilogue_fn, no_compute_fn, ctx
    )


@inline(.always)
def split_k_reduce[
    ComputeFnType: ElementwiseComputeFn, //
](
    c: TileTensor[mut=True, ...],
    work_space: TileTensor[mut=False, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Reduces a split-K workspace by summing across K partitions and stores
    `compute_fn` of each reduced output into `c`.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).

    Args:
        c: Output tile of shape `(M, N)` that receives the result.
        work_space: Read-only tile of shape `(num_partitions, M, N)`
            holding the per-partition partial sums to be reduced.
        compute_fn: Maps each output index and reduced value to the value
            to store.
        ctx: Device context used to launch the reduction kernel.
    """
    _split_k_reduce_impl[has_epilogue_fn=False, has_compute_fn=True](
        c, work_space, no_epilogue_fn, compute_fn, ctx
    )


@inline(.always)
def _split_k_reduce_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c: TileTensor[mut=True, ...],
    work_space: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime c_type = c.dtype
    comptime simd_width = simd_width_of[c_type, target=ctx.target]()
    var num_partitions = Int(work_space.dim[0]())
    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())

    @inline(.always)
    def _reduce[simd_width: Int, alignment: Int = 1](c_coord: Coord) {var}:
        var idx = Coord(Idx[0], c_coord[0], c_coord[1])
        var vec = work_space.load[width=simd_width](idx)
        for k in range(1, num_partitions):
            vec += work_space.load[width=simd_width](
                (k, c_coord[0], c_coord[1])
            )

        comptime align = align_of[SIMD[c_type, simd_width]]()

        comptime if has_epilogue_fn:
            epilogue_fn[c_type, simd_width, alignment=align](
                c_coord,
                vec.cast[c_type](),
            )
        else:
            var out = vec.cast[c_type]()
            comptime if has_compute_fn:
                out = compute_fn[c_type, simd_width, alignment=align](
                    c_coord,
                    out,
                )
            c.store((c_coord[0], c_coord[1]), out)

    elementwise[
        simd_width,
        _trace_description="matmul_split_k_reduce",
    ](_reduce, (M, N), ctx)


@inline(.always)
def _multistage_gemm_amd[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Launches the AMD CDNA `transpose_b` multistage GEMM kernels."""
    comptime assert (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and transpose_b
    ), "_multistage_gemm_amd requires an AMD CDNA GPU and transpose_b"
    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())

    @inline(.always)
    def _launch_pingpong[kernel_config: KernelConfig]() raises {imm}:
        var grid = (
            ceildiv(N, kernel_config.block_shape[1]),
            ceildiv(M, kernel_config.block_shape[0]),
        )
        comptime kernel_type = AMDPingPongMatmul[
            a_type,
            b_type,
            c_type,
            kernel_config,
            enable_swizzle=True,
        ]
        comptime if has_epilogue_fn:
            comptime k = kernel_type.run_with_epilogue_fn[
                type_of(a).LayoutType,
                type_of(b).LayoutType,
                type_of(c).LayoutType,
                type_of(a).Engine,
                type_of(b).Engine,
                type_of(c).Engine,
                EpilogueFnType,
            ]
            ctx.enqueue_function[k](
                a,
                b,
                c,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=grid,
                    block_dim=kernel_config.num_threads(),
                ),
                host_args=(epilogue_fn,),
            )
        elif has_compute_fn:
            comptime k = kernel_type.run_with_compute_fn[
                type_of(a).LayoutType,
                type_of(b).LayoutType,
                type_of(c).LayoutType,
                type_of(a).Engine,
                type_of(b).Engine,
                type_of(c).Engine,
                ComputeFnType,
            ]
            ctx.enqueue_function[k](
                a,
                b,
                c,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=grid,
                    block_dim=kernel_config.num_threads(),
                ),
                host_args=(compute_fn,),
            )
        else:
            comptime k = kernel_type.run[
                type_of(a).LayoutType,
                type_of(b).LayoutType,
                type_of(c).LayoutType,
                type_of(a).Engine,
                type_of(b).Engine,
                type_of(c).Engine,
            ]
            ctx.enqueue_function[k](
                a,
                b,
                c,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=grid,
                    block_dim=kernel_config.num_threads(),
                ),
            )

    @inline(.always)
    def _launch_amd_matmul[
        matmul_config: MatmulConfig[a_type, b_type, c_type, True]
    ]() raises {imm}:
        comptime kernel_type = AMDMatmul[
            a_type,
            b_type,
            c_type,
            True,
            matmul_config,
        ]
        comptime if has_epilogue_fn:
            comptime k = kernel_type.run_with_epilogue_fn[
                c.LayoutType,
                a.LayoutType,
                b.LayoutType,
                c.Engine,
                a.Engine,
                b.Engine,
                EpilogueFnType,
            ]
            ctx.enqueue_function[k](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=matmul_config.grid_dim(M, N),
                    block_dim=matmul_config.block_dim(),
                ),
                host_args=(epilogue_fn,),
            )
        elif has_compute_fn:
            comptime k = kernel_type.run_with_compute_fn[
                c.LayoutType,
                a.LayoutType,
                b.LayoutType,
                c.Engine,
                a.Engine,
                b.Engine,
                ComputeFnType,
            ]
            ctx.enqueue_function[k](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=matmul_config.grid_dim(M, N),
                    block_dim=matmul_config.block_dim(),
                ),
                host_args=(compute_fn,),
            )
        else:
            comptime k = kernel_type.run[
                c.LayoutType,
                a.LayoutType,
                b.LayoutType,
                c.Engine,
                a.Engine,
                b.Engine,
            ]
            ctx.enqueue_function[k](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=matmul_config.grid_dim(M, N),
                    block_dim=matmul_config.block_dim(),
                ),
            )

    comptime if a_type.is_float8():
        # FP8 dispatch: ping-pong for large shapes, standard for small.
        comptime pingpong_config = KernelConfig(
            block_shape=(256, 256, 128),
            warp_shape=(128, 64, 128),
            mma_shape=(16, 16, 128),
        )
        comptime skinny_config = KernelConfig(
            block_shape=(128, 256, 128),
            warp_shape=(64, 64, 128),
            mma_shape=(16, 16, 128),
        )
        comptime std_config = MatmulConfig[a_type, b_type, c_type, True](
            block_tile_shape=config.block_tile_shape,
            warp_tile_shape=config.warp_tile_shape,
            mma_shape=config.mma_shape,
            num_pipeline_stages=config.num_pipeline_stages,
        )

        # Dispatch heuristic (from Llama3-405B TP=4 benchmarks).
        if N >= 4096:
            if M >= 600:
                _launch_pingpong[pingpong_config]()
            elif M >= 256:
                _launch_pingpong[skinny_config]()
            else:
                _launch_amd_matmul[std_config]()
        else:
            if M >= 750:
                _launch_pingpong[skinny_config]()
            else:
                _launch_amd_matmul[std_config]()
    else:
        comptime bf16_config = MatmulConfig[a_type, b_type, c_type, True](
            block_tile_shape=config.block_tile_shape,
            warp_tile_shape=config.warp_tile_shape,
            mma_shape=config.mma_shape,
            num_pipeline_stages=config.num_pipeline_stages,
            num_warp_k_partitions=config.num_warp_k_partitions,
        )
        _launch_amd_matmul[bf16_config]()


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    ctx: DeviceContext,
) raises:
    """TileTensor overload of `multistage_gemm`. Dispatches to a GEMM kernel
    over the native TileTensor operands; the device-side pipeline is driven
    by `TileTensorIter` views.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)` receiving the matmul result.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        ctx: Device context used to enqueue the kernel.
    """
    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())

    logger.info("------ Dispatching to Multistage GEMM ------")
    logger.info(config)

    comptime if (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and transpose_b
    ):
        _multistage_gemm_amd[
            transpose_b=transpose_b,
            config=config,
            has_epilogue_fn=False,
            has_compute_fn=False,
        ](c, a, b, no_epilogue_fn, no_compute_fn, ctx)
    else:
        logger.info("Executing: standard GEMM (no split-K)")
        comptime gemm_kernel_type = multistage_gemm_kernel[
            CLT=c.LayoutType,
            ALT=a.LayoutType,
            BLT=b.LayoutType,
            c_linear_idx_type=c.linear_idx_type,
            a_linear_idx_type=a.linear_idx_type,
            b_linear_idx_type=b.linear_idx_type,
            c_engine=c.Engine,
            a_engine=a.Engine,
            b_engine=b.Engine,
            config=config,
        ]
        ctx.enqueue_function[gemm_kernel_type](
            c,
            a,
            b,
            execution_config=GridBlockLaunchConfig(
                grid_dim=config.grid_dim(M, N),
                block_dim=config.block_dim(),
                shared_mem_bytes=config.shared_mem_usage(),
            ),
        )


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Runs `multistage_gemm`, storing the output through an epilogue
    closure value.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)`. Only its shape is read.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        epilogue_fn: Stores each output element.
        ctx: Device context used to enqueue the kernel.
    """
    logger.info("------ Dispatching to Multistage GEMM ------")
    logger.info(config)
    comptime if (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and transpose_b
    ):
        _multistage_gemm_amd[
            transpose_b=transpose_b,
            config=config,
            has_epilogue_fn=True,
            has_compute_fn=False,
        ](c, a, b, epilogue_fn, no_compute_fn, ctx)
    else:
        logger.info("Executing: standard GEMM (no split-K)")
        comptime gemm_kernel_type = multistage_gemm_kernel_epilogue_fn[
            CLT=c.LayoutType,
            ALT=a.LayoutType,
            BLT=b.LayoutType,
            c_linear_idx_type=c.linear_idx_type,
            a_linear_idx_type=a.linear_idx_type,
            b_linear_idx_type=b.linear_idx_type,
            c_engine=c.Engine,
            a_engine=a.Engine,
            b_engine=b.Engine,
            config=config,
            EpilogueFnType=EpilogueFnType,
        ]
        var M = Int(c.dim[0]())
        var N = Int(c.dim[1]())
        ctx.enqueue_function[gemm_kernel_type](
            c,
            a,
            b,
            execution_config=GridBlockLaunchConfig(
                grid_dim=config.grid_dim(M, N),
                block_dim=config.block_dim(),
                shared_mem_bytes=config.shared_mem_usage(),
            ),
            host_args=(epilogue_fn,),
        )


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Runs `multistage_gemm`, storing `compute_fn(idx, a @ b)` into `c`.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)` receiving the result.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        compute_fn: Maps each output index and value to the value to store.
        ctx: Device context used to enqueue the kernel.
    """
    logger.info("------ Dispatching to Multistage GEMM ------")
    logger.info(config)
    comptime if (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and transpose_b
    ):
        _multistage_gemm_amd[
            transpose_b=transpose_b,
            config=config,
            has_epilogue_fn=False,
            has_compute_fn=True,
        ](c, a, b, no_epilogue_fn, compute_fn, ctx)
    else:
        logger.info("Executing: standard GEMM (no split-K)")
        comptime gemm_kernel_type = multistage_gemm_kernel_compute_fn[
            CLT=c.LayoutType,
            ALT=a.LayoutType,
            BLT=b.LayoutType,
            c_linear_idx_type=c.linear_idx_type,
            a_linear_idx_type=a.linear_idx_type,
            b_linear_idx_type=b.linear_idx_type,
            c_engine=c.Engine,
            a_engine=a.Engine,
            b_engine=b.Engine,
            config=config,
            ComputeFnType=ComputeFnType,
        ]
        var M = Int(c.dim[0]())
        var N = Int(c.dim[1]())
        ctx.enqueue_function[gemm_kernel_type](
            c,
            a,
            b,
            execution_config=GridBlockLaunchConfig(
                grid_dim=config.grid_dim(M, N),
                block_dim=config.block_dim(),
                shared_mem_bytes=config.shared_mem_usage(),
            ),
            host_args=(compute_fn,),
        )


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    runtime_config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    ctx: DeviceContext,
) raises:
    """TileTensor overload of `multistage_gemm` with runtime config.
    Constrains c to mut=True because `split_k_reduce` requires a mutable
    output tensor.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)` receiving the matmul result;
            must be mutable because `split_k_reduce` writes the reduced
            sum back into it.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        runtime_config: Runtime `MatmulConfig` carrying the number of
            K partitions used for the split-K reduction path; when
            `num_k_partitions` is greater than 1 the kernel writes
            partial sums to a workspace and reduces them into `c`.
        ctx: Device context used to enqueue the kernel and allocate the
            split-K workspace.
    """
    _multistage_gemm_runtime_impl[
        transpose_b=transpose_b,
        config=config,
        has_epilogue_fn=False,
        has_compute_fn=False,
    ](c, a, b, runtime_config, no_epilogue_fn, no_compute_fn, ctx)


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    runtime_config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Runs `multistage_gemm` with runtime config, storing the output
    through an epilogue closure value.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)`. Only its shape is read.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        runtime_config: Runtime `MatmulConfig` carrying the number of
            K partitions used for the split-K reduction path.
        epilogue_fn: Stores each output element.
        ctx: Device context used to enqueue the kernel and allocate the
            split-K workspace.
    """
    _multistage_gemm_runtime_impl[
        transpose_b=transpose_b,
        config=config,
        has_epilogue_fn=True,
        has_compute_fn=False,
    ](c, a, b, runtime_config, epilogue_fn, no_compute_fn, ctx)


def multistage_gemm[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    runtime_config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Runs `multistage_gemm` with runtime config, storing
    `compute_fn(idx, a @ b)` into `c`.

    Parameters:
        c_type: DType of the output tile `c` elements (inferred).
        a_type: DType of the input tile `a` elements (inferred).
        b_type: DType of the input tile `b` elements (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: Whether `b` is accessed transposed, so its row `y`
            is read as `b[y, i]` instead of `b[i, y]`.
        config: Compile-time `MatmulConfig` selecting the block tile,
            warp tile, MMA shape, and pipeline stages for the kernel.

    Args:
        c: Output tile of shape `(M, N)` receiving the result.
        a: Input tile of shape `(M, K)`.
        b: Input tile of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        runtime_config: Runtime `MatmulConfig` carrying the number of
            K partitions used for the split-K reduction path.
        compute_fn: Maps each output index and value to the value to store.
        ctx: Device context used to enqueue the kernel and allocate the
            split-K workspace.
    """
    _multistage_gemm_runtime_impl[
        transpose_b=transpose_b,
        config=config,
        has_epilogue_fn=False,
        has_compute_fn=True,
    ](c, a, b, runtime_config, no_epilogue_fn, compute_fn, ctx)


@inline(.always)
def _multistage_gemm_runtime_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c: TileTensor[mut=True, c_type, ...],
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    runtime_config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())

    logger.info("------ Dispatching to Multistage GEMM ------")
    logger.info(config)
    logger.info("K partitions:", runtime_config.num_k_partitions)

    if runtime_config.num_k_partitions > 1:
        logger.info(
            "Executing: split-K with parallel reduction (workspace-based)"
        )
        comptime work_space_type = config.split_k_reduction_type
        var work_space_data = ctx.enqueue_create_buffer[work_space_type](
            runtime_config.num_k_partitions * M * N
        )
        var tensor_work_space = TileTensor(
            work_space_data, row_major(runtime_config.num_k_partitions, M, N)
        )

        comptime gemm_kernel_type = multistage_gemm_split_k_kernel[
            CLT=c.LayoutType,
            ALT=a.LayoutType,
            BLT=b.LayoutType,
            work_space_type=work_space_type,
            WLT=tensor_work_space.LayoutType,
            transpose_b=transpose_b,
            c_linear_idx_type=c.linear_idx_type,
            a_linear_idx_type=a.linear_idx_type,
            b_linear_idx_type=b.linear_idx_type,
            workspace_linear_idx_type=tensor_work_space.linear_idx_type,
            config=config,
        ]

        comptime if ctx.target.is_amd_gpu() and not has_amd_rdna_gpu_accelerator():
            ctx.enqueue_function[gemm_kernel_type](
                c,
                a,
                b,
                tensor_work_space,
                Int32(runtime_config.num_k_partitions),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=runtime_config.grid_dim(M, N),
                    block_dim=runtime_config.block_dim(),
                ),
            )
        else:
            ctx.enqueue_function[gemm_kernel_type](
                c,
                a,
                b,
                tensor_work_space,
                Int32(runtime_config.num_k_partitions),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=runtime_config.grid_dim(M, N),
                    block_dim=runtime_config.block_dim(),
                    shared_mem_bytes=runtime_config.shared_mem_usage(),
                ),
            )

        _split_k_reduce_impl[
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, tensor_work_space, epilogue_fn, compute_fn, ctx)

        _ = work_space_data^
        return

    # Dispatch w/o split K
    comptime if (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and transpose_b
    ):
        _multistage_gemm_amd[
            transpose_b=transpose_b,
            config=config,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](c, a, b, epilogue_fn, compute_fn, ctx)
    else:
        logger.info("Executing: standard GEMM (no split-K)")
        comptime if has_epilogue_fn:
            comptime gemm_kernel_type = multistage_gemm_kernel_epilogue_fn[
                CLT=c.LayoutType,
                ALT=a.LayoutType,
                BLT=b.LayoutType,
                c_linear_idx_type=c.linear_idx_type,
                a_linear_idx_type=a.linear_idx_type,
                b_linear_idx_type=b.linear_idx_type,
                c_engine=c.Engine,
                a_engine=a.Engine,
                b_engine=b.Engine,
                config=config,
                EpilogueFnType=EpilogueFnType,
            ]
            ctx.enqueue_function[gemm_kernel_type](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=runtime_config.grid_dim(M, N),
                    block_dim=runtime_config.block_dim(),
                    shared_mem_bytes=runtime_config.shared_mem_usage(),
                ),
                host_args=(epilogue_fn,),
            )
        elif has_compute_fn:
            comptime gemm_kernel_type = multistage_gemm_kernel_compute_fn[
                CLT=c.LayoutType,
                ALT=a.LayoutType,
                BLT=b.LayoutType,
                c_linear_idx_type=c.linear_idx_type,
                a_linear_idx_type=a.linear_idx_type,
                b_linear_idx_type=b.linear_idx_type,
                c_engine=c.Engine,
                a_engine=a.Engine,
                b_engine=b.Engine,
                config=config,
                ComputeFnType=ComputeFnType,
            ]
            ctx.enqueue_function[gemm_kernel_type](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=runtime_config.grid_dim(M, N),
                    block_dim=runtime_config.block_dim(),
                    shared_mem_bytes=runtime_config.shared_mem_usage(),
                ),
                host_args=(compute_fn,),
            )
        else:
            comptime gemm_kernel_type = multistage_gemm_kernel[
                CLT=c.LayoutType,
                ALT=a.LayoutType,
                BLT=b.LayoutType,
                c_linear_idx_type=c.linear_idx_type,
                a_linear_idx_type=a.linear_idx_type,
                b_linear_idx_type=b.linear_idx_type,
                c_engine=c.Engine,
                a_engine=a.Engine,
                b_engine=b.Engine,
                config=config,
            ]
            ctx.enqueue_function[gemm_kernel_type](
                c,
                a,
                b,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=runtime_config.grid_dim(M, N),
                    block_dim=runtime_config.block_dim(),
                    shared_mem_bytes=runtime_config.shared_mem_usage(),
                ),
            )
