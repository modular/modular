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

"""Provides grouped matrix multiplication kernels for CPU, AMD, and NVIDIA GPU targets."""

from std.collections import Optional
from std.bit import count_trailing_zeros
from std.math import ceildiv, sqrt
from std.sys import align_of, simd_width_of, size_of
from std.sys.info import (
    has_amd_rdna_gpu_accelerator,
)

from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    GridBlockLaunchConfig,
    default_accelerator,
)
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.host.info import H100, _is_sm10x_gpu, _is_sm12x_gpu, is_gpu
from max.gpu import (
    WARP_SIZE,
    block_dim,
    block_idx,
    global_idx,
    lane_id,
    thread_idx,
)
import max.gpu.primitives.warp as warp
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id
from std.collections.string.string_span import get_static_string

from max.gpu.compute.arch.mma_nvidia_sm100 import *
from max.gpu.compute.arch.tcgen05 import *
from algorithm.bisect import bisect_right
from layout import (
    Coord,
    Idx,
    TensorEngine,
    TensorLayout,
    TileTensor,
    UNKNOWN_VALUE,
    row_major,
)

from std.utils.coord import Coord
from std.utils.numerics import get_accum_type

from .matmul.gpu.sm90.dispatch import _find_largest_bn_for_sm90_matmul
from .matmul.gpu.sm90.grouped_matmul import grouped_matmul_sm90
from .matmul.vendor.blas import matmul as vendor_matmul
from .grouped_gemv import (
    GROUPED_GEMV_MAX_ROWS,
    grouped_gemv_decode,
)
from .utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    no_compute_fn,
    lora_qkv_plane_row_offset,
    no_epilogue_fn,
)
from .utils_gpu import MatmulConfig, _bk_base
from .grouped_matmul_sm100 import grouped_matmul_sm100_persistent
from .grouped_matmul_tile_scheduler import warp_scan_pays

from .matmul.gpu import (
    _amdgpu_matmul_build_block_shape_list,
    _amdgpu_matmul_config_from_block_shape,
)
from .matmul.gpu.amd import AMDMatmul
from .matmul.gpu.apple.matmul2d_fp8 import enqueue_grouped_matmul2d_fp8
from .matmul.gpu.apple.grouped_matmul import (
    enqueue_apple_grouped_matmul,
)
from std.algorithm import vectorize


# ===----------------------------------------------------------------------=== #
# Naive grouped matmul
# ===----------------------------------------------------------------------=== #


# grouped matmul computes:
# for i in range(num_active_experts)
#     C[a_offsets[i]:a_offsets[i+1], :] = A[a_offsets[i]:a_offsets[i+1], :] @ B[expert_ids[i], :, :].T


@__name(t"naive_grouped_matmul_kernel_{c_type}_{a_type}_{b_type}")
def naive_grouped_matmul_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    a_offsets_engine: TensorEngine,
    expert_ids_engine: TensorEngine,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    *,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
    a_plane_splits: Tuple[Int, Int] = (0, 0),
](
    c: TileTensor[mut=True, c_type, CLayout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[mut=False, a_type, ALayout, MutAnyOrigin, Engine=a_engine],
    b: TileTensor[mut=False, b_type, BLayout, MutAnyOrigin, Engine=b_engine],
    a_offsets: TileTensor[
        mut=False,
        .uint32,
        AOffsetsLayout,
        MutAnyOrigin,
        Engine=a_offsets_engine,
    ],
    expert_ids: TileTensor[
        mut=False,
        .int32,
        ExpertIdsLayout,
        MutAnyOrigin,
        Engine=expert_ids_engine,
    ],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    """Computes one element per thread of the grouped matmul product ``C[a_offsets[z]:a_offsets[z+1], :] = A[...] @ B[expert_ids[z], :, :].T`` for each active expert ``z``, with an optional elementwise epilogue.

    Skips the matmul for ``expert == -1`` (inactive LoRA blocks) but still
    invokes the elementwise lambda when provided.
    """
    comptime assert a_offsets.flat_rank == 1, "a_offsets must be rank 1"
    comptime assert expert_ids.flat_rank == 1, "expert_ids must be rank 1"
    comptime assert c.flat_rank == 2, "c must be rank 2"
    comptime assert a.flat_rank == 2, "a must be rank 2"
    comptime assert b.flat_rank == 3, "b must be rank 3"

    var M: Int = Int(a_offsets[block_idx.z + 1] - a_offsets[block_idx.z])
    var N = Int(b.dim[1]())
    var K = Int(b.dim[2]())

    var a_start_row = rebind[UInt32](a_offsets[block_idx.z])

    var expert = rebind[Int32](expert_ids[block_idx.z])
    var b_expert_off = Int(expert) * N * K

    # indices in current matmul
    var n = global_idx.x
    var m = global_idx.y

    if n >= N or m >= M:
        return

    # Per-output-column-region activation row offset. Default 0; the LoRA-B QKV
    # expand uses it to pick the matching Q/K/V plane of the `[3M, R]` planar
    # shrink output. `a` is then `[3 * M_total, K]`, so the per-plane row stride
    # is `a.dim[0] // 3`; the offset is `plane(n) * stride`.
    var a_row_off = 0
    comptime if a_plane_splits[0] > 0:
        a_row_off = lora_qkv_plane_row_offset[a_plane_splits](
            Int(n), Int(a.dim[0]()) // 3
        )
    var a_expert_off = (Int(a_start_row) + a_row_off) * K

    comptime accum_type = get_accum_type[a_type]()

    var accum = Scalar[accum_type](0.0)

    # avoid doing matmul if expert is -1. We use this value to indicate that
    # the block is not active for LoRA use cases.
    # NOTE: we still call elementwise lambda even if expert is -1
    if expert != -1:
        var a_flat = a.reshape(row_major(a.num_elements()))
        var b_flat = b.reshape(row_major(b.num_elements()))
        for k in range(K):
            accum += (
                rebind[Scalar[a_type]](
                    a_flat.load((a_expert_off + m * K + k,))
                ).cast[accum_type]()
                * rebind[Scalar[b_type]](
                    b_flat.load((b_expert_off + n * K + k,))
                ).cast[accum_type]()
            )

    var idx = Coord(Int(a_start_row) + m, n)
    var out = accum.cast[c_type]()
    comptime if has_epilogue_fn:
        epilogue_fn[c_type, 1, alignment=1](idx, out)
    else:
        comptime if has_compute_fn:
            out = compute_fn[c_type, 1, alignment=1](idx, out)
        c.reshape(row_major(c.num_elements())).store(
            (Int(a_start_row) * N + m * N + n,), out
        )


@always_inline
def _find_tile_group[
    BM: Int,
    AOffsetsLayout: TensorLayout,
    a_offsets_engine: TensorEngine,
](
    a_offsets: TileTensor[
        mut=False,
        .uint32,
        AOffsetsLayout,
        MutAnyOrigin,
        Engine=a_offsets_engine,
    ],
    num_groups: Int,
    tile: Int,
) -> Tuple[UInt32, Int]:
    """Finds the group that owns a flat tile index.

    Group ``g`` owns ``ceildiv(M_g, BM)`` consecutive tiles, so the tiles of
    all groups form one list. Returns the owning group and the tile's index
    within it, or ``(num_groups, 0)`` if ``tile`` is past the last group.

    Each step covers ``WARP_SIZE`` groups at once, one per lane, so empty
    groups cost nothing extra. Must be called by every lane of a warp.

    Args:
        a_offsets: Row offsets of the groups, ``num_groups + 1`` entries.
        num_groups: Number of groups.
        tile: Flat tile index.

    Returns:
        The owning group and the tile's index within it.
    """
    var target = UInt32(tile)
    # Tiles owned by the groups before the current step.
    var tiles_seen = UInt32(0)
    for base in range(0, num_groups, WARP_SIZE):
        var g = base + lane_id()
        var group_tiles = UInt32(0)
        if g < num_groups:
            group_tiles = ceildiv(
                UInt32(a_offsets[g + 1]) - UInt32(a_offsets[g]), UInt32(BM)
            )
        # Inclusive prefix sum: tiles owned by this lane's group and all
        # groups before it.
        var tiles_through_group = tiles_seen + warp.prefix_sum(group_tiles)
        # The first lane that passes `target` owns it; empty groups cannot
        # be that lane.
        var passed = warp.vote[.uint64](tiles_through_group > target)
        if passed != 0:
            var owner_lane = UInt32(count_trailing_zeros(passed))
            # Inclusive sum, so subtract the owner's own tiles to get where
            # its tiles start.
            var first_tile = warp.shuffle_idx(
                tiles_through_group - group_tiles, owner_lane
            )
            return (UInt32(base) + owner_lane, Int(target - first_tile))
        tiles_seen = warp.shuffle_idx(
            tiles_through_group, UInt32(WARP_SIZE - 1)
        )
    return (UInt32(num_groups), 0)


@__name(t"grouped_matmul_amd_{a_type}_{b_type}_{c_type}")
def grouped_matmul_amd_kernel_launcher[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    LayoutC: TensorLayout,
    LayoutA: TensorLayout,
    LayoutB: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    a_offsets_engine: TensorEngine,
    expert_ids_engine: TensorEngine,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    c_tensor: TileTensor[
        mut=True, c_type, LayoutC, MutAnyOrigin, Engine=c_engine
    ],
    a_tensor: TileTensor[a_type, LayoutA, MutAnyOrigin, Engine=a_engine],
    b_tensor: TileTensor[b_type, LayoutB, MutAnyOrigin, Engine=b_engine],
    a_offsets: TileTensor[
        mut=False,
        .uint32,
        AOffsetsLayout,
        MutAnyOrigin,
        Engine=a_offsets_engine,
    ],
    expert_ids: TileTensor[
        mut=False,
        .int32,
        ExpertIdsLayout,
        MutAnyOrigin,
        Engine=expert_ids_engine,
    ],
    num_active_experts: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    """Computes the AMD GPU grouped matmul by dispatching per-expert tiles through ``AMDMatmul``, with separate zero-fill handling for inactive (``expert_id == -1``) blocks.

    For active experts, delegates the per-tile matmul (and optional
    elementwise epilogue) to ``AMDMatmul``. For inactive experts, zeroes the
    output row range, or invokes the epilogue with zero values, so that
    LoRA-style inactive blocks still produce a defined output.
    """
    comptime assert a_offsets.flat_rank == 1, "a_offsets must be rank 1"
    comptime assert expert_ids.flat_rank == 1, "expert_ids must be rank 1"
    comptime assert transpose_b, "Only support transposed B in grouped matmul."

    comptime BM = config.block_tile_shape[0]

    # `block_idx.y` is a flat BM-row tile index over all groups; the host
    # sizes it with an upper bound in `grouped_matmul_amd`.
    var group, tile_m = _find_tile_group[BM](
        a_offsets, Int(num_active_experts), block_idx.y
    )
    if group == UInt32(num_active_experts):
        return
    var M = UInt32(a_offsets[group + 1]) - UInt32(a_offsets[group])

    comptime N = c_tensor.static_shape[1]
    comptime K = b_tensor.static_shape[1]

    var expert_id = rebind[Int32](expert_ids[group])
    var a_start_row = rebind[UInt32](a_offsets[group])

    # 64-bit offsets. B passes Int32 once the bf16 expert stack exceeds 4 GiB
    # (Kimi K3 gate/up at 8 devices), and the wrapped pointer reads out of
    # bounds without erroring. A and C scale with token rows and fit today,
    # but a large `max_batch_input_tokens` would wrap them too.
    var a_ptr = a_tensor.unsafe_ptr().unsafe_offset(Int(a_start_row) * Int(K))
    var b_ptr = b_tensor.unsafe_ptr().unsafe_offset(
        Int(expert_id) * Int(N) * Int(K)
    )
    var c_ptr = c_tensor.unsafe_ptr().unsafe_offset(Int(a_start_row) * Int(N))

    comptime has_any_epilogue = has_epilogue_fn or has_compute_fn

    # Takes this group's rows from 0; the epilogues take rows of all of `c`.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def group_epilogue_fn[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {
        var epilogue_fn, var compute_fn, var c_ptr, var a_start_row
    }:
        comptime assert idx.rank == 2, "the matmul epilogue contract is rank 2"
        var row = Int(idx[0])
        var col = Int(idx[1])
        var row_idx = Coord(Int(a_start_row) + row, col)
        comptime if has_compute_fn:
            c_ptr.unsafe_offset(row * N).unsafe_offset(col).unsafe_store[
                alignment=alignment
            ](
                rebind[SIMD[c_type, width]](
                    compute_fn[dtype, width, alignment=alignment](row_idx, val)
                )
            )
        else:
            epilogue_fn[dtype, width, alignment=alignment](row_idx, val)

    # Only perform matmul if expert_id is not -1
    # AMD matmul kernel performs the epilogue function
    if expert_id != -1:
        var c_tile = TileTensor(c_ptr, row_major(M, Idx[N]))
        var a_tile = TileTensor(a_ptr, row_major(M, Idx[K]))
        var b_tile = TileTensor(b_ptr, row_major[N, K]())
        comptime matmul = AMDMatmul[a_type, b_type, c_type, transpose_b, config]
        comptime if has_any_epilogue:
            matmul._run_at_tile_impl[
                has_epilogue_fn=True, has_compute_fn=False
            ](
                c_tile,
                a_tile,
                b_tile,
                tile_m,
                block_idx.x,
                group_epilogue_fn,
                no_compute_fn,
            )
        else:
            matmul.run_at_tile(c_tile, a_tile, b_tile, tile_m, block_idx.x)

    # Perform the epilogue function separately if expert_id is -1
    else:
        comptime if has_any_epilogue:
            comptime BM = config.block_tile_shape[0]
            comptime BN = config.block_tile_shape[1]
            comptime vec_width = simd_width_of[c_type]()
            comptime alignment = align_of[SIMD[c_type, vec_width]]()

            var block_m = tile_m
            var block_n = block_idx.x

            # Early exit if this block is completely outside the matrix bounds
            if UInt32(block_m * BM) >= M:
                return

            comptime threads_per_block = 256
            comptime elements_per_thread = ceildiv(BM * BN, threads_per_block)

            var tid: Int = thread_idx.x
            var thread_start = tid * elements_per_thread
            var thread_end = min(thread_start + elements_per_thread, BM * BN)

            var elements_to_process = thread_end - thread_start

            @inline(.always)
            def process_elements[width: Int](idx: Int) {mut}:
                var elem_idx = thread_start + idx
                var tile_row, tile_col = divmod(elem_idx, BN)
                var local_row: UInt32 = UInt32(block_m * BM + tile_row)
                var local_col: UInt32 = UInt32(block_n * BN + tile_col)

                if local_row < M:
                    var remaining_in_row = UInt32(N) - local_col
                    var remaining_in_tile_row = BN - tile_col
                    var actual_width = min(
                        width,
                        min(Int(remaining_in_row), remaining_in_tile_row),
                    )

                    if actual_width == width and local_col + UInt32(
                        width
                    ) <= UInt32(N):
                        group_epilogue_fn[
                            c_type,
                            width,
                            alignment=align_of[SIMD[c_type, width]](),
                        ](
                            (Int(local_row), Int(local_col)),
                            SIMD[c_type, width](0.0),
                        )
                    else:
                        for i in range(actual_width):
                            if local_col + UInt32(i) < UInt32(N):
                                group_epilogue_fn[c_type, 1, alignment=1](
                                    (
                                        Int(local_row),
                                        Int(local_col + UInt32(i)),
                                    ),
                                    SIMD[c_type, 1](0.0),
                                )

            vectorize[vec_width](elements_to_process, process_elements)
        else:
            var c_tile = TileTensor(c_ptr, row_major(M, Idx[N]))
            _ = c_tile.fill(0.0)


@inline(.always)
def dispatch_amd_matmul_by_block_shape[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    transpose_b: Bool,
    N: Int,
    K: Int,
    default_block_tile_shape: Tuple[Int, Int, Int],
    use_heuristic: Bool = False,
    *,
    LauncherFnType: ImplicitlyCopyable
    & def[
        config: MatmulConfig[a_type, b_type, c_type, transpose_b]
    ]() raises -> None,
](launcher_fn: LauncherFnType, M: Int, ctx: DeviceContext) raises:
    """Dispatches to the best kernel configuration based on runtime M dimension.
    """

    comptime if use_heuristic:
        comptime block_shape_list = _amdgpu_matmul_build_block_shape_list[N]()

        # Auto-tune block shape selection: Find the configuration that minimizes
        # SM idle time by scoring how evenly work distributes across all SMs.
        # Lower score = better load balance (fewer idle SMs in the last wave).
        var best_idx = -1
        var best_score = Int.max
        var sm_count = ctx.default_device_info.sm_count

        comptime for i in range(len(block_shape_list)):
            comptime block_shape = block_shape_list[i]
            comptime block_m = block_shape[0]
            comptime block_n = block_shape[1]
            comptime n_blocks = ceildiv(N, block_n)

            var m_blocks = ceildiv(M, block_m)
            var total_blocks = m_blocks * n_blocks
            var batch, extra = divmod(total_blocks - 1, sm_count)
            var score = batch * sm_count + (sm_count - extra - 1)

            if score < best_score:
                best_idx = i
                best_score = score

        # Dispatch to the best configuration if found
        comptime for i in range(len(block_shape_list)):
            if best_idx == i:
                comptime config = _amdgpu_matmul_config_from_block_shape[
                    c_type,
                    a_type,
                    b_type,
                    transpose_b,
                    K,
                    pdl_level=PDLLevel(),
                ](block_shape_list[i])
                launcher_fn[config]()
                return

    # Fallback to default config
    @inline(.always)
    def default_config_launcher[
        block_m: Int,
        block_n: Int,
        block_k: Int,
    ]() raises {imm}:
        comptime default_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            block_tile_shape=(block_m, block_n, block_k),
            warp_tile_shape=(
                block_m // 2,
                block_n // 2,
                block_k,
            ),
            num_pipeline_stages=1,
            num_k_partitions=1,
        )
        launcher_fn[default_config]()

    # auto-tuned sizes
    match (M, N, K):
        case (128, 256, 256):
            default_config_launcher[32, 32, 128]()
        case (256, 512, 1024):
            default_config_launcher[32, 32, 128]()
        case (384, 768, 1024):
            default_config_launcher[32, 64, 128]()
        case (1977, 192, 1024):
            default_config_launcher[64, 96, 128]()
        case (1977, 1280, 1024):
            default_config_launcher[96, 96, 64]()
        case _:
            default_config_launcher[64, 64, 64]()


def grouped_matmul_amd[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    *,
    transpose_b: Bool = True,
    block_tile_shape: Tuple[Int, Int, Int] = (128, 128, 64),
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[a_type, address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    max_num_tokens_per_expert: Int,
    b: TileTensor[b_type, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    num_active_experts: Int,
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """Launches the AMD grouped matmul kernel, selecting the best block-tile configuration for the runtime M dimension via ``dispatch_amd_matmul_by_block_shape``.

    The epilogues are as in `grouped_matmul`.
    """
    comptime assert a_offsets.flat_rank == 1, "a_offsets must be rank 1"
    comptime assert expert_ids.flat_rank == 1, "expert_ids must be rank 1"
    comptime assert b.flat_rank == 3, "b must be rank 3"

    if num_active_experts == 0 or max_num_tokens_per_expert == 0:
        return

    comptime num_experts = b.static_shape[0]
    comptime N = b.static_shape[1]
    comptime K = b.static_shape[2]

    # `a_offsets` lives on the device (stale during graph capture); `a` holds
    # exactly the routed rows.
    var total_M = Int(a.dim(0))

    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime assert K % BK == 0

    # Reshape b from (num_experts, N, K) to (num_experts*N, K) for 2D view
    var b_2d = b.reshape(row_major[num_experts * N, K]())

    comptime block_dim = 256

    @inline(.always)
    def launch_kernel[
        config: MatmulConfig[a_type, b_type, c_type, transpose_b]
    ]() raises {
        c,
        a,
        b_2d,
        a_offsets,
        expert_ids,
        num_active_experts,
        max_num_tokens_per_expert,
        epilogue_fn,
        compute_fn,
        ctx,
    }:
        comptime kernel = grouped_matmul_amd_kernel_launcher[
            c_type,
            a_type,
            b_type,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b_2d).LayoutType,
            type_of(a_offsets).LayoutType,
            type_of(expert_ids).LayoutType,
            transpose_b,
            config,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b_2d).Engine,
            type_of(a_offsets).Engine,
            type_of(expert_ids).Engine,
            EpilogueFnType,
            ComputeFnType,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ]
        # Flat tile grid; sum_g ceildiv(M_g, BM) is bounded both by
        # ceildiv(total rows, BM) + nonempty groups and by nonempty groups *
        # ceildiv(max M, BM). Empty groups own no tiles, and at most one group
        # per routed row is nonempty, which keeps small-batch decode from
        # launching a tile per expert.
        var nonempty_groups = min(num_active_experts, Int(a.dim(0)))
        var grid_y = min(
            ceildiv(Int(a.dim(0)), config.block_tile_shape[0])
            + nonempty_groups,
            nonempty_groups
            * ceildiv(max_num_tokens_per_expert, config.block_tile_shape[0]),
        )
        ctx.enqueue_function[kernel](
            c,
            a,
            b_2d,
            a_offsets,
            expert_ids,
            Int32(num_active_experts),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(ceildiv(N, config.block_tile_shape[1]), grid_y, 1),
                block_dim=(block_dim),
            ),
            host_args=(epilogue_fn, compute_fn),
        )

    # Dispatch to the best configuration based on runtime dimensions
    dispatch_amd_matmul_by_block_shape[
        c_type,
        a_type,
        b_type,
        transpose_b,
        N,
        K,
        block_tile_shape,
    ](launch_kernel, total_M, ctx)


# ===----------------------------------------------------------------------=== #
# Entry Point and Dispatch (TileTensor overloads)
# ===----------------------------------------------------------------------=== #


def _sm100_warp_scan[warp_size: Int](rows: Int, num_groups: Int) -> Bool:
    """Returns whether the SM100 grouped matmul at the 32-token tile scans its
    groups a warp at a time.

    Beyond `warp_scan_pays`, it asks for two warps of groups: this kernel's
    scan was measured from 128 groups.

    Parameters:
        warp_size: Warp size of the device that runs the kernel.

    Args:
        rows: Total rows over all groups.
        num_groups: Group count.

    Returns:
        True to launch the warp scan, False for the scalar walk.
    """
    return num_groups >= 2 * warp_size and warp_scan_pays(rows, num_groups)


@inline(.always)
def grouped_matmul[
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    *,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
    a_plane_splits: Tuple[Int, Int] = (0, 0),
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    expert_usage_stats: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    ctx: DeviceContext,
    host_stats: Optional[Tuple[Int, Int]] = None,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """TileTensor implementation of `grouped_matmul`.

    `expert_usage_stats` is a rank-1 uint32 *device* tensor laid out as
    `[max_tokens_per_expert, num_active_experts]` (from `moe_create_indices`).
    The SM100 persistent kernel reads `num_active_experts` from it on-device.
    The SM90/AMD/naive paths need host scalars for their launch grid, so they
    resolve them via `resolve_usage_stats` below.

    `host_stats` is an optional `(max_tokens_per_expert, num_active_experts)`
    pair already known on the host. When set, the SM90/AMD/naive paths use it
    directly instead of copying `expert_usage_stats` back from the device; the
    host-scalar overload passes it so those callers skip the copy.

    SM100 picks its group scheduler from the group count and the row count of
    `c`. The group count is `host_stats[1]` when given, else the static expert
    count of `b`.

    With `has_epilogue_fn`, `epilogue_fn` stores each output at its
    `(row, col)` in `c`, and groups whose expert id is -1 pass it zeros.
    With `has_compute_fn`, `compute_fn` maps each value before the kernel's
    own store; SM100 applies it in registers and keeps its TMA store.

    `pdl_level` only affects the SM100 persistent kernel. Above
    `PDLLevel.OFF` it waits for the predecessor grid before its first read of
    the routing tensors and activations; `PDLLevel.OVERLAP_AT_BEGINNING` also
    releases dependent grids right after its TMEM allocation instead of at the
    end. Other backends ignore it.
    """
    comptime assert c.rank == 2 and c.flat_rank == 2
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 3 and b.flat_rank == 3
    comptime assert a_offsets.rank == 1 and a_offsets.flat_rank == 1
    comptime assert expert_ids.rank == 1 and expert_ids.flat_rank == 1

    comptime c_type = c.dtype
    comptime a_type = a.dtype
    comptime b_type = b.dtype

    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "a store epilogue and a compute epilogue are mutually exclusive"

    comptime is_expert_shape_static = (
        b.static_shape[0] != UNKNOWN_VALUE
        and b.static_shape[1] != UNKNOWN_VALUE
        and b.static_shape[2] != UNKNOWN_VALUE
        and a.static_shape[1] != UNKNOWN_VALUE
        and c.static_shape[1] != UNKNOWN_VALUE
    )
    # The SM90 and SM100 TMA/UMMA warp-specialized kernels only support a
    # 16-bit (or smaller) C output: their TMA store path is sized for the
    # 16-bit output tile and `blackwell_tma_umma_warp_specialized_kernel`
    # hard-asserts `c_type != float32`. A float32 C output (e.g. an
    # un-quantized float32 model running LoRA, where the LoRA grouped matmul
    # inherits the float32 activation dtype) must fall through to the naive
    # path, which accumulates in float32 and supports a float32 store + epilogue.
    comptime c_is_fp32 = c_type == .float32
    # The activation plane select (per-output-column-region) is implemented in
    # the SM100 persistent load stage and the naive kernel only. When it is set
    # (`a_plane_splits[0] > 0`), disable the SM90 and AMD paths so dispatch falls
    # through to naive on those targets (the same generic behavior as before this
    # feature existed).
    comptime a_plane_select_on = a_plane_splits[0] > 0
    comptime is_sm90_kernel_applicable = (
        ctx.default_device_info == H100.gpu_info()
        and is_expert_shape_static
        and not c_is_fp32
        and not a_plane_select_on
    )
    comptime is_sm100_kernel_applicable = (
        _is_sm10x_gpu(ctx.default_device_info)
        and is_expert_shape_static
        and not c_is_fp32
    )
    # GB10 (sm_121) has neither the SM90 nor the SM100 grouped kernel, so a
    # bfloat16 MoE would otherwise fall through to the scalar naive kernel. One
    # dense matmul per active expert reuses a tuned kernel instead, at the cost
    # of one launch per expert.
    comptime is_by_expert_applicable = (
        _is_sm12x_gpu(ctx.default_device_info)
        and a_type == b_type
        and (a_type == .bfloat16 or a_type == .float16)
        and is_expert_shape_static
        and not a_plane_select_on
        and not has_epilogue_fn
        and not has_compute_fn
    )

    # `grouped_matmul_amd` is only valid when `K` is aligned to `BK` and
    # at least `2 * BK`. If there's only a single K tile,
    # the 2-stage software pipeline will reprocess it causing incorrect outputs.
    comptime amd_bk = _bk_base[a_type, amd_kernel=True]()
    comptime static_K = b.static_shape[2]
    comptime is_amd_kernel_applicable = (
        ctx.target.is_amd_gpu()
        and not has_amd_rdna_gpu_accelerator()
        and is_expert_shape_static
        and static_K >= 2 * amd_bk
        and static_K % amd_bk == 0
        and not a_plane_select_on
    )

    # Apple weight-only FP8 (W8A16) MoE: bf16 activation x float8_e4m3fn weight.
    # Routes to the tiled simdgroup-MMA grouped kernel (the FP8 analog of the
    # dense Apple FP8 Linear) instead of the scalar-cast `naive_grouped_matmul`.
    # The tiled store applies an epilogue passed as a value; the plane select
    # falls through to naive. Pre-M5 Apple also falls through (the M5 native-fp8
    # MMA is unvalidated pre-M5). CUDA/AMD builds compile this branch out
    # (`ctx.target.is_apple_gpu()` is comptime).
    comptime is_apple_fp8_moe_applicable = (
        ctx.target.is_apple_gpu()
        and a_type == .bfloat16
        and b_type == .float8_e4m3fn
        and is_expert_shape_static
        and not a_plane_select_on
    )
    # Apple bf16 x bf16 or fp16 x fp16: grouped GEMV at decode, grouped
    # simdgroup MMA at prefill. The plane select is only implemented by the
    # naive kernel. Compiled out off Apple.
    comptime is_apple_grouped_matmul_applicable = (
        ctx.target.is_apple_gpu()
        and a_type == b_type
        and (a_type == .bfloat16 or a_type == .float16)
        and is_expert_shape_static
        and not a_plane_select_on
    )

    @inline(.always)
    def description_fn() {var c, var a, var b, imm} -> String:
        # fmt: off
        return String(
            "(gpu",
            ";A=", Int(c.dim[0]()), "x", Int(a.dim[1]()), "x", a_type,
            ";C=", Int(c.dim[0]()), "x", Int(c.dim[1]()), "x", c_type,
            ";num_experts=", Int(b.dim[0]()),
            ")"
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        get_static_string[
            "grouped_matmul_",
            String(t"{a_type}x{b_type}_to_{c_type}"),
            "_has_epilogue" if has_epilogue_fn or has_compute_fn else "",
        ](),
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(ctx),
    ):
        # Resolve the host scalars the SM90/AMD/naive launch grids need. Prefer
        # caller-supplied `host_stats`; otherwise copy them from
        # `expert_usage_stats` (device->host + sync). The SM100 persistent path
        # reads the device tensor directly and never calls this.
        @inline(.always)
        def resolve_usage_stats() raises {imm} -> Tuple[Int, Int]:
            if case .some(host_stats) = host_stats:
                return host_stats
            # The sync below aborts an in-flight device-graph capture. On AMD
            # use host-known upper bounds instead: no group has more rows than
            # `a`, and `moe_create_indices` always reports every expert active.
            comptime if (
                ctx.target.is_amd_gpu() and not has_amd_rdna_gpu_accelerator()
            ):
                return (Int(a.dim(0)), Int(expert_ids.dim(0)))
            var host_buf = ctx.enqueue_create_host_buffer[.uint32](2)
            var dev_buf = DeviceBuffer[.uint32](
                ctx,
                expert_usage_stats.unsafe_ptr().as_unsafe_any_origin(),
                2,
                owning=False,
            )
            ctx.enqueue_copy(dst_buf=host_buf, src_buf=dev_buf)
            ctx.synchronize()
            return (Int(host_buf[0]), Int(host_buf[1]))

        comptime if is_sm90_kernel_applicable:
            comptime static_N = c.static_shape[1]
            comptime BN = _find_largest_bn_for_sm90_matmul[a_type, static_N]()
            comptime mma_k = 32 // size_of[a_type]()
            comptime wgmma_shape = (64, BN, mma_k)

            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]

            grouped_matmul_sm90[
                wgmma_shape=wgmma_shape,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                c,
                a,
                a_offsets,
                max_num_tokens_per_expert,
                b,
                expert_ids,
                num_active_experts,
                ctx,
                epilogue_fn,
                compute_fn,
            )
        elif is_sm100_kernel_applicable:
            comptime N = b.static_shape[1]
            comptime K = b.static_shape[2]
            # Pad contiguous bytes to the UMMA minimum K (32 bytes)
            # so BK is always large enough for the UMMA instruction.
            comptime MMA_K = 32 // size_of[a_type]()
            comptime contiguous_bytes = max(K, MMA_K) * size_of[a_type]()

            def get_swizzle_mode(contiguous_bytes: Int) -> TensorMapSwizzle:
                if contiguous_bytes >= TensorMapSwizzle.SWIZZLE_128B.bytes():
                    return TensorMapSwizzle.SWIZZLE_128B
                elif contiguous_bytes >= TensorMapSwizzle.SWIZZLE_64B.bytes():
                    return TensorMapSwizzle.SWIZZLE_64B
                elif contiguous_bytes >= TensorMapSwizzle.SWIZZLE_32B.bytes():
                    return TensorMapSwizzle.SWIZZLE_32B
                else:
                    return TensorMapSwizzle.SWIZZLE_NONE

            comptime a_swizzle = get_swizzle_mode(contiguous_bytes)
            comptime b_swizzle = a_swizzle
            comptime BK = (a_swizzle.bytes() // size_of[a_type]())
            # For cta_group = 2, N must be divisible by 256 to ensure correct tiling and memory alignment for the kernel.
            comptime cta_group = 2 if N % 256 == 0 else 1
            comptime warp_size = ctx.default_device_info.warp_size

            @inline(.always)
            def launch[mma_n: Int, warp_scan: Bool = False]() raises {imm}:
                comptime config = MatmulConfig[a_type, b_type, c_type, True](
                    block_tile_shape=(128, mma_n // cta_group, BK),
                    mma_shape=(128 * cta_group, mma_n, MMA_K),
                    cluster_shape=(cta_group, 1, 1),
                )
                grouped_matmul_sm100_persistent[
                    c_type=c_type,
                    a_type=a_type,
                    b_type=b_type,
                    transpose_b=True,
                    config=config,
                    cta_group=cta_group,
                    a_swizzle=a_swizzle,
                    b_swizzle=b_swizzle,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    a_plane_splits=a_plane_splits,
                    pdl_level=pdl_level,
                    warp_scan=warp_scan,
                ](
                    c,
                    a,
                    a_offsets,
                    b,
                    expert_ids,
                    expert_usage_stats,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )

            @inline(.always)
            def launch_32() raises {imm}:
                comptime if b.static_shape[0] >= 2 * warp_size:
                    # Without `host_stats`, the static expert count is the
                    # group count: the ragged MoE op passes every expert as a
                    # group.
                    var num_groups = b.static_shape[0]
                    if case .some(stats) = host_stats:
                        num_groups = stats[1]
                    if _sm100_warp_scan[warp_size](Int(c.dim[0]()), num_groups):
                        launch[32, warp_scan=True]()
                        return
                launch[32]()

            # A token tile narrower than an expert's rows streams that
            # expert's weights once per tile, so size it to the busiest
            # expert, about m + 3 * sqrt(m) rows at m rows per expert. The
            # one-CTA config was only checked at 32.
            comptime if cta_group == 2:
                var m = Float64(Int(c.dim[0]())) / Float64(b.static_shape[0])
                var busiest = m + 3 * sqrt(m)
                if busiest > 64:
                    launch[128]()
                elif busiest > 32:
                    launch[64]()
                else:
                    launch_32()
            else:
                launch_32()
        elif is_by_expert_applicable:
            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]
            # One launch covers every active expert. A group of a few rows
            # takes the kernel that splits K across the CTA; taller groups stay
            # on the tiled path, where this GEMV was measured nine times slower
            # (time to first token 2.1 s to 19.7 s on a 24-layer MoE).
            comptime gemv_row_bytes = 16 // size_of[a_type]()
            var aligned_k = Int(b.dim[2]()) % gemv_row_bytes == 0
            if max_num_tokens_per_expert <= GROUPED_GEMV_MAX_ROWS and aligned_k:
                grouped_gemv_decode(
                    c,
                    a.as_imm(),
                    b.as_imm(),
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                )
            else:
                naive_grouped_matmul[
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    a_plane_splits=a_plane_splits,
                ](
                    c,
                    a,
                    b,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )
        elif is_amd_kernel_applicable:
            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]
            grouped_matmul_amd[
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                c,
                a,
                a_offsets,
                max_num_tokens_per_expert,
                b,
                expert_ids,
                num_active_experts,
                ctx,
                epilogue_fn,
                compute_fn,
            )
        elif is_apple_fp8_moe_applicable:
            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]
            # M5 has the native fp8-operand simdgroup MMA; pre-M5 Apple falls
            # back to the dtype-generic naive kernel (still correct there).
            if ctx.compute_capability() >= 5:
                # The tiled launcher is hard-typed W8A16 (bf16 A, fp8 B); rebind
                # the dispatch's abstract-dtype operands to the concrete types
                # the guard already proves (mirrors the dense Apple matmul
                # dispatch in `matmul/gpu/__init__.mojo`).
                comptime ABf16 = TileTensor[
                    .bfloat16,
                    type_of(a).LayoutType,
                    type_of(a).origin,
                    address_space=type_of(a).address_space,
                    linear_idx_type=type_of(a).linear_idx_type,
                    Engine=type_of(a).Engine,
                ]
                comptime BFp8 = TileTensor[
                    .float8_e4m3fn,
                    type_of(b).LayoutType,
                    type_of(b).origin,
                    address_space=type_of(b).address_space,
                    linear_idx_type=type_of(b).linear_idx_type,
                    Engine=type_of(b).Engine,
                ]
                enqueue_grouped_matmul2d_fp8[
                    c_type=c_type,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                ](
                    c,
                    rebind[ABf16](a),
                    rebind[BFp8](b),
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )
            else:
                naive_grouped_matmul[
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    a_plane_splits=a_plane_splits,
                ](
                    c,
                    a,
                    b,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )
        elif is_apple_grouped_matmul_applicable:
            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]
            if ctx.compute_capability() >= 5:
                enqueue_apple_grouped_matmul[
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                ](
                    c,
                    a,
                    b,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )
            else:
                naive_grouped_matmul[
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    a_plane_splits=a_plane_splits,
                ](
                    c,
                    a,
                    b,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    epilogue_fn,
                    compute_fn,
                )
        else:
            var stats = resolve_usage_stats()
            var max_num_tokens_per_expert = stats[0]
            var num_active_experts = stats[1]
            naive_grouped_matmul[
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                a_plane_splits=a_plane_splits,
            ](
                c,
                a,
                b,
                a_offsets,
                expert_ids,
                max_num_tokens_per_expert,
                num_active_experts,
                ctx,
                epilogue_fn,
                compute_fn,
            )


@inline(.always)
def grouped_matmul[
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    *,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
    a_plane_splits: Tuple[Int, Int] = (0, 0),
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """Host-scalar overload for callers (LoRA SGMV, tests, benchmarks) that hold
    the usage stats as scalars rather than a `moe_create_indices` device tensor.

    The SM100 persistent kernel reads the stats on-device, so the scalars are
    staged into a 2-element device buffer. They are also forwarded via
    `host_stats` so the SM90/AMD/naive paths read them directly rather than
    copying the staged buffer back to the host -- i.e. no host->device->host
    round-trip. The staged buffer is consumed only on SM100; this overload is
    off the MoE decode path, so its small staging cost does not matter.
    """
    var usage_stats_buf = ctx.enqueue_create_buffer[.uint32](2)
    with usage_stats_buf.map_to_host() as host:
        host[0] = UInt32(max_num_tokens_per_expert)
        host[1] = UInt32(num_active_experts)
    var expert_usage_stats = TileTensor(usage_stats_buf, row_major(2))
    grouped_matmul[
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
        a_plane_splits=a_plane_splits,
        pdl_level=pdl_level,
    ](
        c,
        a,
        b,
        a_offsets,
        expert_ids,
        expert_usage_stats,
        ctx,
        host_stats=(max_num_tokens_per_expert, num_active_experts),
        epilogue_fn=epilogue_fn,
        compute_fn=compute_fn,
    )
    _ = usage_stats_buf^


@inline(.always)
def naive_grouped_matmul[
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    *,
    transpose_b: Bool = True,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
    a_plane_splits: Tuple[Int, Int] = (0, 0),
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[mut=False, address_space=.generic, ...],
    b: TileTensor[mut=False, address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """TileTensor primary implementation of `naive_grouped_matmul`."""
    comptime assert c.rank == 2 and c.flat_rank == 2
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 3 and b.flat_rank == 3
    comptime assert a_offsets.rank == 1 and a_offsets.flat_rank == 1
    comptime assert expert_ids.rank == 1 and expert_ids.flat_rank == 1
    comptime assert transpose_b, "Only support transposed B in grouped matmul."

    comptime kernel = naive_grouped_matmul_kernel[
        c.dtype,
        a.dtype,
        b.dtype,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
        type_of(c).Engine,
        type_of(a).Engine,
        type_of(b).Engine,
        type_of(a_offsets).Engine,
        type_of(expert_ids).Engine,
        EpilogueFnType,
        ComputeFnType,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
        a_plane_splits=a_plane_splits,
    ]
    ctx.enqueue_function[kernel](
        c,
        a.as_imm(),
        b.as_imm(),
        a_offsets,
        expert_ids,
        execution_config=GridBlockLaunchConfig(
            grid_dim=(
                ceildiv(Int(c.dim[1]()), 32),
                ceildiv(max_num_tokens_per_expert, 16),
                num_active_experts,
            ),
            block_dim=(32, 16, 1),
        ),
        host_args=(epilogue_fn, compute_fn),
    )


# ===----------------------------------------------------------------------=== #
# Rowwise / per-token dynamic-scaled FP8 grouped matmul (SM100 B200)
# ===----------------------------------------------------------------------=== #
#
# Serves compressed-tensors FP8-dynamic MoE layers (per-output-channel weight
# scale + per-token dynamic activation scale), e.g.
# ``RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic``: rowwise scales that
# the 128x128 blockwise grouped FP8 kernel
# (``grouped_matmul_dynamic_scaled_fp8``) cannot express (it hard-asserts
# ``(1,128,128)`` scale granularity).
#
# Two kernels: on SM100 with a bf16 output the op runs the persistent
# tensor-core grouped GEMM and applies the scales in its compute epilogue; the
# tiled CUDA-core kernel below is the path for every other target (all AMD
# GPUs) and for fp32/fp16 output or shapes the TMA path cannot take.
#
# The simplification vs. the blockwise kernel: there is NO per-K scale
# streaming. We accumulate the FP8 x FP8 products in fp32 over the FULL K, then
# apply a SINGLE epilogue scale:
#
#     out[t, n] = (sum_k a[t, k] * b[expert, n, k]) * a_scale[t] * b_scale[expert, n]
#
# Correctness invariants (mirrors the dense rowwise path in
# ``fp8_quantization.matmul_dynamic_scaled_fp8`` and the blockwise grouped
# reference ``naive_blockwise_scaled_fp8_grouped_matmul``):
#   1. ``a_scale`` is indexed by the GLOBAL ragged row ``a_start_row + m``,
#      NOT the per-expert local row ``m``.
#   2. ``b_scale`` is indexed by the REAL expert id ``expert_ids[z]``, NOT the
#      group index ``z`` (these differ for sparse routing).
#   3. Accumulate in fp32; scale ONCE after the full-K reduction. A partial-K
#      rescale would be silently wrong.
#   4. Empty groups (M == 0) produce no work; ``expert == -1`` (LoRA-style
#      inactive block) skips the matmul and stores the zero reduction for the
#      rows of its range.


def _stage_usage_stats_kernel[
    pdl_level: PDLLevel
](
    stats: MutPointer[UInt32, MutAnyOrigin],
    max_num_tokens_per_expert: UInt32,
    num_active_experts: UInt32,
):
    """Writes `[max_num_tokens_per_expert, num_active_experts]` to device memory.

    The SM100 persistent grouped GEMM reads its expert count from a device
    tensor, but the rowwise FP8 op only carries host scalars. The scalars are
    kernel arguments here, so the staging stays capturable in a device graph.
    """
    comptime if pdl_level > PDLLevel.OFF:
        # Release the GEMM first so its prologue overlaps the quantize grid in
        # front of us. The wait keeps this grid from finishing before that
        # predecessor does, so the GEMM's own wait, which only names this grid,
        # also covers the predecessor's writes. The chain test does not fail
        # when it is removed, so no test pins it.
        launch_dependent_grids()
        wait_on_dependent_grids()
    stats[] = max_num_tokens_per_expert
    stats.unsafe_offset(1)[] = num_active_experts


# Tile geometry of the tiled CUDA-core rowwise FP8 grouped matmul (the
# non-tensor-core path). One CTA covers `block_dim.y * _ROW_TILE_REG_M` ragged
# rows by `_ROW_TILE_N` output channels, and each thread owns a
# `_ROW_TILE_REG_M` x `_ROW_TILE_REG_N` block of that tile: every activation
# vector it loads feeds `_ROW_TILE_REG_N` multiply-adds and every weight vector
# feeds `_ROW_TILE_REG_M`, which is the reuse the one-thread-per-output kernel
# this replaces could not get. The vector width along K is the device's own
# (`simd_width_of`, one 128-bit load of fp8 on both NVIDIA and CDNA), and the
# lanes per CTA follow `WARP_SIZE`; neither is a pinned count. The CTA's row
# extent is a launch parameter because how many rows a group has is a host
# scalar; `_ROW_TILE_MAX_THREADS_M` caps it.
comptime _ROW_TILE_THREADS_N = WARP_SIZE
comptime _ROW_TILE_REG_N = 2
comptime _ROW_TILE_REG_M = 2
comptime _ROW_TILE_N = _ROW_TILE_THREADS_N * _ROW_TILE_REG_N
comptime _ROW_TILE_MAX_THREADS_M = 8


@__name(t"grouped_matmul_rowwise_scaled_fp8_kernel_{c_type}_{a_type}_{b_type}")
def grouped_matmul_rowwise_scaled_fp8_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    accum_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    AScalesLayout: TensorLayout,
    BScalesLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    a_scales_engine: TensorEngine,
    b_scales_engine: TensorEngine,
    a_offsets_engine: TensorEngine,
    expert_ids_engine: TensorEngine,
    *,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, c_type, CLayout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[mut=False, a_type, ALayout, MutAnyOrigin, Engine=a_engine],
    b: TileTensor[mut=False, b_type, BLayout, MutAnyOrigin, Engine=b_engine],
    a_scales: TileTensor[
        mut=False,
        a_scales_type,
        AScalesLayout,
        MutAnyOrigin,
        Engine=a_scales_engine,
    ],
    b_scales: TileTensor[
        mut=False,
        b_scales_type,
        BScalesLayout,
        MutAnyOrigin,
        Engine=b_scales_engine,
    ],
    a_offsets: TileTensor[
        mut=False,
        .uint32,
        AOffsetsLayout,
        MutAnyOrigin,
        Engine=a_offsets_engine,
    ],
    expert_ids: TileTensor[
        mut=False,
        .int32,
        ExpertIdsLayout,
        MutAnyOrigin,
        Engine=expert_ids_engine,
    ],
):
    """Computes the tiled grouped FP8 matmul with rowwise weight scales and per-token activation scales, accumulating in fp32 and applying a single post-reduction scale.

    For each token ``t`` in group ``g``'s row range and output channel ``n``,
    computes ``out[t, n] = (sum_k a[t, k] * b[expert, n, k]) * a_scale[t] * b_scale[expert, n]``.
    The ``a_scale`` is indexed by the global ragged row and ``b_scale`` by the
    real expert id, per the correctness invariants documented in the file
    header. Skips the matmul for ``expert == -1`` (inactive LoRA blocks), which
    writes zeros like an all-zero reduction does.

    Each thread owns a ``_ROW_TILE_REG_M`` x ``_ROW_TILE_REG_N`` block of the
    CTA's output tile and walks K one device vector at a time, widening each
    fp8 vector once and reusing it across its register block, so
    the K loop spends two multiply-adds per widened operand instead of two
    scalar loads and two converts. The thread block's M extent is a runtime
    value (``block_dim.y``): the launcher shrinks it for a decode-shaped
    expert so lanes are not spent on rows no token reaches.
    """
    comptime assert transpose_b, "Only support transposed B (B is [E, N, K])."
    comptime assert (
        accum_type == .float32
    ), "Only float32 accumulation is supported."
    comptime assert a_offsets.flat_rank == 1, "a_offsets must be rank 1"
    comptime assert expert_ids.flat_rank == 1, "expert_ids must be rank 1"
    comptime assert c.flat_rank == 2, "c must be rank 2"
    comptime assert a.flat_rank == 2, "a must be rank 2"
    comptime assert b.flat_rank == 3, "b must be rank 3 ([E, N, K])"
    comptime assert a_scales.flat_rank == 2, "a_scales must be rank 2 ([T, 1])"
    comptime assert (
        b_scales.flat_rank == 3
    ), "b_scales must be rank 3 ([E, N, 1])"

    # Every input is produced on device by the preceding grids (routing
    # offsets, quantized activations and their scales), and the kernel has no
    # CTA-local setup to hoist, so the wait goes before the first read.
    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()
        comptime if pdl_level == PDLLevel.OVERLAP_AT_BEGINNING:
            launch_dependent_grids()

    var M: Int = Int(a_offsets[block_idx.z + 1] - a_offsets[block_idx.z])
    var N = Int(b.dim[1]())
    var K = Int(b.dim[2]())

    var a_start_row = rebind[UInt32](a_offsets[block_idx.z])
    var a_expert_off = Int(a_start_row) * K

    var expert = rebind[Int32](expert_ids[block_idx.z])
    var b_expert_off = Int(expert) * N * K

    # First (row, channel) of this thread's register block inside the CTA tile.
    # The tile's M extent follows the launch's block_dim.y, which the launcher
    # shrinks for a decode-shaped expert.
    var m = (
        block_idx.y * (block_dim.y * _ROW_TILE_REG_M)
        + thread_idx.y * _ROW_TILE_REG_M
    )
    var n = block_idx.x * _ROW_TILE_N + thread_idx.x * _ROW_TILE_REG_N

    if n >= N or m >= M:
        # Every thread of the block issues the release, in-bounds or not.
        comptime if (
            pdl_level > PDLLevel.OFF
            and pdl_level != PDLLevel.OVERLAP_AT_BEGINNING
        ):
            launch_dependent_grids()
        return

    # Second row and channel of the register block, clamped so a partial edge
    # tile re-reads a valid row or channel instead of branching inside the K
    # loop. The stores at the end are what stays guarded.
    var m1 = min(m + 1, M - 1)
    var n1 = min(n + 1, N - 1)

    var dot00 = Scalar[accum_type](0.0)
    var dot01 = Scalar[accum_type](0.0)
    var dot10 = Scalar[accum_type](0.0)
    var dot11 = Scalar[accum_type](0.0)

    # ``expert == -1`` marks an inactive (LoRA) block; skip the matmul, which
    # leaves the zero reduction every output of the block stores.
    if expert != -1:
        var a_flat = a.reshape(row_major(a.num_elements()))
        var b_flat = b.reshape(row_major(b.num_elements()))
        var a_row0 = a_expert_off + m * K
        var a_row1 = a_expert_off + m1 * K
        var b_row0 = b_expert_off + n * K
        var b_row1 = b_expert_off + n1 * K

        # A vector load needs every row start aligned to the device's vector
        # width: `K` a multiple of it covers the row stride, and both buffers
        # starting on a vector boundary covers the base address. Only the first
        # is a compile-time fact -- a contiguous view can begin one byte into a
        # larger buffer -- so the base is checked at runtime. Both terms are
        # uniform over the grid, so this branch is not divergent.
        comptime k_tile = simd_width_of[a_type, target=default_accelerator()]()
        var base_aligned = (
            a_flat.unsafe_ptr().is_aligned_to[.of[SIMD[a_type, k_tile]]()]()
            and b_flat.unsafe_ptr().is_aligned_to[.of[SIMD[b_type, k_tile]]()]()
        )
        if K % k_tile == 0 and base_aligned:
            var acc00 = SIMD[accum_type, k_tile](0.0)
            var acc01 = SIMD[accum_type, k_tile](0.0)
            var acc10 = SIMD[accum_type, k_tile](0.0)
            var acc11 = SIMD[accum_type, k_tile](0.0)
            for k in range(0, K, k_tile):
                var a0 = a_flat.load[width=k_tile]((a_row0 + k,)).cast[
                    accum_type
                ]()
                var a1 = a_flat.load[width=k_tile]((a_row1 + k,)).cast[
                    accum_type
                ]()
                var b0 = b_flat.load[width=k_tile]((b_row0 + k,)).cast[
                    accum_type
                ]()
                var b1 = b_flat.load[width=k_tile]((b_row1 + k,)).cast[
                    accum_type
                ]()
                acc00 += a0 * b0
                acc01 += a0 * b1
                acc10 += a1 * b0
                acc11 += a1 * b1
            dot00 = acc00.reduce_add()
            dot01 = acc01.reduce_add()
            dot10 = acc10.reduce_add()
            dot11 = acc11.reduce_add()
        else:
            for k in range(K):
                var a0 = rebind[Scalar[a_type]](
                    a_flat.load((a_row0 + k,))
                ).cast[accum_type]()
                var a1 = rebind[Scalar[a_type]](
                    a_flat.load((a_row1 + k,))
                ).cast[accum_type]()
                var b0 = rebind[Scalar[b_type]](
                    b_flat.load((b_row0 + k,))
                ).cast[accum_type]()
                var b1 = rebind[Scalar[b_type]](
                    b_flat.load((b_row1 + k,))
                ).cast[accum_type]()
                dot00 += a0 * b0
                dot01 += a0 * b1
                dot10 += a1 * b0
                dot11 += a1 * b1

    # Apply the rowwise + per-token scale ONCE after the full-K reduction
    # (correctness invariant #3). a_scale is per global token (invariant #1);
    # b_scale is per (real expert, output channel) (invariant #2).
    comptime assert a_scales.flat_rank == 2
    comptime assert b_scales.flat_rank == 3
    var out00 = Scalar[accum_type](0.0)
    var out01 = Scalar[accum_type](0.0)
    var out10 = Scalar[accum_type](0.0)
    var out11 = Scalar[accum_type](0.0)
    if expert != -1:
        var a_scale0 = rebind[Scalar[a_scales_type]](
            a_scales[Int(a_start_row) + m, 0]
        ).cast[accum_type]()
        var a_scale1 = rebind[Scalar[a_scales_type]](
            a_scales[Int(a_start_row) + m1, 0]
        ).cast[accum_type]()
        var b_scale0 = rebind[Scalar[b_scales_type]](
            b_scales[Int(expert), n, 0]
        ).cast[accum_type]()
        var b_scale1 = rebind[Scalar[b_scales_type]](
            b_scales[Int(expert), n1, 0]
        ).cast[accum_type]()
        out00 = dot00 * a_scale0 * b_scale0
        out01 = dot01 * a_scale0 * b_scale1
        out10 = dot10 * a_scale1 * b_scale0
        out11 = dot11 * a_scale1 * b_scale1

    var c_flat = c.reshape(row_major(c.num_elements()))
    var c_off = Int(a_start_row) * N + m * N + n
    c_flat.store((c_off,), out00.cast[c_type]())
    if n1 != n:
        c_flat.store((c_off + 1,), out01.cast[c_type]())
    if m1 != m:
        c_flat.store((c_off + N,), out10.cast[c_type]())
        if n1 != n:
            c_flat.store((c_off + N + 1,), out11.cast[c_type]())

    comptime if (
        pdl_level > PDLLevel.OFF and pdl_level != PDLLevel.OVERLAP_AT_BEGINNING
    ):
        launch_dependent_grids()


@inline(.always)
def grouped_matmul_rowwise_dynamic_scaled_fp8[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    //,
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, Engine=_, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, Engine=_, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, Engine=_, ...],
    a_scales: TileTensor[
        mut=False, a_scales_type, address_space=.generic, Engine=_, ...
    ],
    b_scales: TileTensor[
        mut=False, b_scales_type, address_space=.generic, Engine=_, ...
    ],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Grouped (ragged MoE) FP8 matmul with rowwise weight + per-token act scales.

    Computes, for each token ``t`` in group ``g``'s row range and each output
    channel ``n``::

        out[t, n] = (sum_k a[t, k] * b[expert_ids[g], n, k])
                    * a_scale[t] * b_scale[expert_ids[g], n]

    On SM100 with a bf16 output and static expert shapes this runs the
    persistent tensor-core grouped GEMM and applies both scales in its compute
    epilogue, so the scale is applied to the bf16-rounded sum. Everywhere else
    it runs a naive CUDA-core kernel that accumulates in fp32 and applies a
    single post-reduction scale.

    Parameters:
        c_type: Output dtype (typically ``bfloat16``).
        a_type: Activation dtype (``float8_e4m3fn``).
        b_type: Weight dtype (``float8_e4m3fn``).
        a_scales_type: Per-token activation scale dtype (``float32``).
        b_scales_type: Per-channel weight scale dtype (``float32``).
        transpose_b: Must be ``True``; ``b`` is ``[E, N, K]``.
        pdl_level: Programmatic dependent launch level; above ``PDLLevel.OFF``
            the kernel waits on its predecessor grid before its first read and
            releases dependent grids when it finishes.
            ``PDLLevel.NO_WAIT_OVERLAP_AT_END`` is rejected, since every input
            of this op is written by the grids before it (defaults to
            ``PDLLevel.ON``).

    Args:
        c: Output ``[total_tokens, N]``.
        a: Activations ``[total_tokens, K]``.
        b: Weights ``[num_experts, N, K]`` (already transposed; K innermost).
        a_scales: Per-token activation scales ``[total_tokens, 1]``.
        b_scales: Per-channel weight scales ``[num_experts, N, 1]``.
        a_offsets: Ragged row offsets ``[num_active_experts + 1]``.
        expert_ids: Real expert ids ``[num_active_experts]``.
        max_num_tokens_per_expert: Max tokens routed to any active expert.
        num_active_experts: Number of active experts (groups).
        ctx: Device context.
    """
    comptime assert c.rank == 2 and c.flat_rank == 2
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 3 and b.flat_rank == 3
    comptime assert a_scales.rank == 2 and a_scales.flat_rank == 2
    comptime assert b_scales.rank == 3 and b_scales.flat_rank == 3
    comptime assert a_offsets.rank == 1 and a_offsets.flat_rank == 1
    comptime assert expert_ids.rank == 1 and expert_ids.flat_rank == 1

    comptime assert transpose_b, "Only support transpose_b = True."
    comptime assert (
        a_type == b_type == .float8_e4m3fn
    ), "input A and B dtype should be float8_e4m3fn"
    comptime assert (
        a_scales_type == .float32 and b_scales_type == .float32
    ), "A and B scales must be float32 for rowwise/per-token granularity"
    comptime assert ctx.target.is_gpu(), (
        "grouped rowwise dynamic scaled fp8 matmul only supports GPUs with"
        " native FP8 support"
    )
    comptime assert pdl_level != PDLLevel.NO_WAIT_OVERLAP_AT_END, (
        "every input of the grouped rowwise fp8 matmul is produced by the"
        " grids before it, so it cannot skip the PDL wait"
    )

    if num_active_experts == 0 or max_num_tokens_per_expert == 0:
        return

    # The tensor-core grouped GEMM accumulates raw FP8 products and rounds them
    # to bf16 before the compute epilogue applies the scales (as the dense
    # rowwise FP8 path does). bf16 only: the unscaled sum can exceed fp16 range,
    # and fp32 output keeps the single-rounding kernel below. The TMA
    # descriptors need 16-byte aligned row strides for C (bf16) and A/B (fp8).
    comptime use_tensor_cores = (
        _is_sm10x_gpu(ctx.default_device_info)
        and c_type == .bfloat16
        and c.static_shape[1] % 8 == 0
        and a.static_shape[1] % 16 == 0
        and b.static_shape[0] != UNKNOWN_VALUE
        and b.static_shape[1] != UNKNOWN_VALUE
        and b.static_shape[2] != UNKNOWN_VALUE
        and a.static_shape[1] != UNKNOWN_VALUE
        and c.static_shape[1] != UNKNOWN_VALUE
    )

    comptime if use_tensor_cores:
        var usage_stats_buf = ctx.enqueue_create_buffer[.uint32](2)
        var usage_stats = TileTensor(usage_stats_buf, row_major(2))
        ctx.enqueue_function[_stage_usage_stats_kernel[pdl_level]](
            usage_stats.unsafe_ptr().as_unsafe_any_origin(),
            UInt32(max_num_tokens_per_expert),
            UInt32(num_active_experts),
            execution_config=pdl_launch_config(
                grid_dim=1,
                block_dim=1,
                pdl_level=pdl_level,
            ),
        )

        @inline(.always)
        def scale_fn[
            dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[dtype, width]) {
            var a_scales,
            var b_scales,
            var a_offsets,
            var expert_ids,
            var num_active_experts,
        } -> SIMD[dtype, width]:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            var row = Int(idx[0])
            var col = Int(idx[1])

            # Last group whose start is at or before `row`; empty groups share
            # a start with their successor, so this lands on the non-empty one.
            var group = max(
                bisect_right(
                    num_active_experts,
                    row,
                    lambda i {a_offsets}: Int(a_offsets[i]),
                )
                - 1,
                0,
            )
            var expert = Int(expert_ids[group])
            if expert < 0:
                return val
            var a_scale = a_scales.load[width=1]((row, Idx[0])).cast[.float32]()
            var b_scale = b_scales.load[width=width](
                (expert, col, Idx[0])
            ).cast[.float32]()
            return (val.cast[.float32]() * a_scale * b_scale).cast[dtype]()

        grouped_matmul[has_compute_fn=True, pdl_level=pdl_level](
            c,
            a.as_imm(),
            b.as_imm(),
            a_offsets,
            expert_ids,
            usage_stats.as_imm(),
            ctx,
            host_stats=(max_num_tokens_per_expert, num_active_experts),
            compute_fn=scale_fn,
        )
        _ = usage_stats_buf^
        return

    # Thread rows in the CTA tile. A decode-shaped expert has fewer rows than
    # the full tile, and the threads of the rows it does not reach would only
    # repeat a neighbour's loads and multiply-adds, so the M extent of the tile
    # follows the widest group in the batch (the kernel reads it back as
    # block_dim.y). One thread row covers `_ROW_TILE_REG_M` rows.
    var rows_per_block = 1
    while (
        rows_per_block < _ROW_TILE_MAX_THREADS_M
        and rows_per_block * _ROW_TILE_REG_M < max_num_tokens_per_expert
    ):
        rows_per_block += 1

    comptime accum_type = get_accum_type[a_type]()

    comptime kernel = grouped_matmul_rowwise_scaled_fp8_kernel[
        c_type,
        a_type,
        b_type,
        a_scales_type,
        b_scales_type,
        accum_type,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(a_scales).LayoutType,
        type_of(b_scales).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
        type_of(c).Engine,
        type_of(a).Engine,
        type_of(b).Engine,
        type_of(a_scales).Engine,
        type_of(b_scales).Engine,
        type_of(a_offsets).Engine,
        type_of(expert_ids).Engine,
        transpose_b=transpose_b,
        pdl_level=pdl_level,
    ]

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        get_static_string[
            "grouped_matmul_rowwise_dynamic_scaled_fp8_",
            String(t"{a_type}x{b_type}_to_{c_type}"),
        ](),
        task_id=get_safe_task_id(ctx),
    ):
        ctx.enqueue_function[kernel](
            c,
            a.as_imm(),
            b.as_imm(),
            a_scales.as_imm(),
            b_scales.as_imm(),
            a_offsets,
            expert_ids,
            execution_config=pdl_launch_config(
                grid_dim=(
                    ceildiv(Int(c.dim[1]()), _ROW_TILE_N),
                    ceildiv(
                        max_num_tokens_per_expert,
                        rows_per_block * _ROW_TILE_REG_M,
                    ),
                    num_active_experts,
                ),
                block_dim=(_ROW_TILE_THREADS_N, rows_per_block, 1),
                pdl_level=pdl_level,
            ),
        )


@inline(.always)
def grouped_matmul_vendor[
    *,
    transpose_b: Bool = True,
    use_tf32: Bool = False,
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[mut=False, address_space=.generic, ...],
    b: TileTensor[mut=False, address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """TileTensor primary implementation of `grouped_matmul_vendor`."""
    comptime assert c.rank == 2 and c.flat_rank == 2
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 3 and b.flat_rank == 3
    comptime assert a_offsets.rank == 1 and a_offsets.flat_rank == 1
    comptime assert expert_ids.rank == 1 and expert_ids.flat_rank == 1
    comptime assert transpose_b, "Only support transposed B in grouped matmul."
    comptime assert (
        a.dtype == b.dtype
    ), "A and B must have the same dtype for vendor BLAS"

    comptime c_type = c.dtype
    comptime a_type = a.dtype
    comptime b_type = b.dtype

    # Extract the output width from the tensor directly.
    var c_N = Int(c.dim[1]())

    @inline(.always)
    def vendor_description_fn() {var c, var a, var b, imm} -> String:
        # fmt: off
        return String(
            "(gpu",
            ";A=", Int(c.dim[0]()), "x", Int(a.dim[1]()), "x", a_type,
            ";C=", Int(c.dim[0]()), "x", Int(c.dim[1]()), "x", c_type,
            ";num_experts=", Int(b.dim[0]()),
            ";num_active_experts=", num_active_experts,
            ";max_num_tokens_per_expert=", max_num_tokens_per_expert,
            ";transpose_b=", transpose_b,
            ")"
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        get_static_string[
            "grouped_matmul_vendor_",
            String(t"{a_type}x{b_type}_to_{c_type}"),
        ](),
        Trace[TraceLevel.OP]._get_detail_str(vendor_description_fn),
        task_id=get_safe_task_id(ctx),
    ):
        var expert_ids_flat = expert_ids.reshape(
            row_major(expert_ids.num_elements())
        )
        var a_offsets_flat = a_offsets.reshape(
            row_major(a_offsets.num_elements())
        )
        for i in range(num_active_experts):
            var expert_id = rebind[Int32](expert_ids_flat.load((i,)))

            var token_start = rebind[UInt32](a_offsets_flat.load((i,)))
            var token_end = rebind[UInt32](a_offsets_flat.load((i + 1,)))
            var num_tokens = Int(token_end - token_start)

            # Skip if no tokens for this expert
            if num_tokens <= 0:
                continue

            # Handle experts with expert_id = -1 by writing zeros
            if expert_id < 0:
                var c_ptr = c.unsafe_ptr().unsafe_offset(
                    Int(token_start) * Int(c_N)
                )
                var buff = DeviceBuffer(
                    ctx, c_ptr, num_tokens * c_N, owning=False
                )
                ctx.enqueue_memset(buff, 0)
                continue

            # Create TileTensor views into the tensors for this expert
            var a_slice = a[Int(token_start) : Int(token_start) + num_tokens, :]
            var b_slice = b[Int(expert_id), :, :]
            var c_slice = c[Int(token_start) : Int(token_start) + num_tokens, :]

            vendor_matmul[use_tf32](
                ctx,
                c_slice,
                a_slice,
                b_slice,
                c_row_major=True,
                transpose_b=transpose_b,
            )
