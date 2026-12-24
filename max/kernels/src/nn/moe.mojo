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
"""Implements Mixture-of-Experts (MoE) routing, token dispatch, and expert computation kernels."""

from std.math import align_up, ceildiv, exp, log1p, tanh
from std.math.uutils import udivmod, umod
from std.memory import unsafe_stack_allocation

from std.atomic import Atomic, Ordering
from max.gpu.sync import BLOCK_SCOPE
from std.sys import simd_width_of
from std.sys._assembly import inlined_assembly
from std.sys.info import align_of, is_amd_gpu, is_nvidia_gpu, size_of

import max.gpu.primitives.warp as warp
import max.gpu.primitives.block as block
from max.algorithm import elementwise
from std.bit import log2_floor, next_power_of_two, pop_count
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    warp_id,
    lane_id,
    thread_idx,
)
from max.gpu.compute.mma import mma
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)
from max.gpu.host.info import is_gpu
from layout import (
    Coord,
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TensorEngine,
    TensorLayout,
    TileTensor,
    row_major,
    stack_allocation as tensor_alloc,
)
from linalg.matmul import matmul
from max.runtime.tracing import Trace, TraceLevel

from std.utils.index import StaticTuple
from std.utils.numerics import isnan, min_or_neg_inf

from nn.activations import sigmoid
from nn.topk import TopK_2


# Experts are visited in chunks of one block width, carrying the running token
# and aligned-scale offsets across chunks, so an expert count above the block
# width costs another pass over the tokens instead of another kernel. Every
# expert count in use today fits in a single chunk.
comptime _BLOCK_THREADS = 512

# A full Metal threadgroup. The kernel runs one threadgroup and strides both
# token passes over it, once per chunk, so wider is faster: on M5 Max decode
# sits at the ~8 us launch floor from 256 threads up, and 65536 ids over 896
# experts take 104 us at 512 threads but 35 us at 1024.
comptime _APPLE_BLOCK_THREADS = 1024


@inline(.always)
def _cta_atomic_scope() -> StaticString:
    """Returns the narrowest atomic scope the target has for CTA-local counters.

    Returns:
        The block-scope syncscope on NVIDIA and AMD, and the default (system)
        scope elsewhere: Metal exposes no block scope, and system scope is
        still correct for shared memory, only slower.
    """
    comptime if is_nvidia_gpu() or is_amd_gpu():
        return BLOCK_SCOPE
    else:
        return ""


@inline(.always)
def _slot_group[
    remap: Bool
](expert: Int, expert_offset: Int, local_experts: Int) -> Int:
    """The group `moe_create_indices_kernel` files a slot of `expert` under.

    Without `remap`, the expert id itself. With it, the local id, and
    `local_experts` for an expert held elsewhere, so those slots form one
    trailing group and still get order/restore entries.
    """
    comptime if remap:
        var local = expert - expert_offset
        if local < 0 or local >= local_experts:
            return local_experts
        return local
    else:
        return expert


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_threads))
)
@__name(t"moe_create_indices_{input_type}{'_slots' if slot_layout else ''}")
def moe_create_indices_kernel[
    input_type: DType,
    restore_type: DType,
    TokenExpertOrderLayoutType: TensorLayout,
    ExpertStartIndicesLayoutType: TensorLayout,
    RestoreTokenOrderLayoutType: TensorLayout,
    ExpertIdsLayoutType: TensorLayout,
    ExpertUsageStatsLayoutType: TensorLayout,
    TopkIdsLayoutType: TensorLayout,
    block_threads: Int = _BLOCK_THREADS,
    _scale_alignment: UInt32 = 128,
    slot_layout: Bool = False,
    slot_stride: Int = 1,
    *,
    TokenExpertOrderEngine: TensorEngine,
    ExpertStartIndicesEngine: TensorEngine,
    RestoreTokenOrderEngine: TensorEngine,
    ExpertIdsEngine: TensorEngine,
    ExpertUsageStatsEngine: TensorEngine,
    TopkIdsEngine: TensorEngine,
](
    token_expert_order: TileTensor[
        mut=True,
        .uint32,
        TokenExpertOrderLayoutType,
        MutAnyOrigin,
        Engine=TokenExpertOrderEngine,
    ],
    expert_start_indices: TileTensor[
        mut=True,
        .uint32,
        ExpertStartIndicesLayoutType,
        MutAnyOrigin,
        Engine=ExpertStartIndicesEngine,
    ],
    restore_token_order: TileTensor[
        mut=True,
        restore_type,
        RestoreTokenOrderLayoutType,
        MutAnyOrigin,
        Engine=RestoreTokenOrderEngine,
    ],
    expert_ids: TileTensor[
        mut=True,
        .int32,
        ExpertIdsLayoutType,
        MutAnyOrigin,
        Engine=ExpertIdsEngine,
    ],
    expert_usage_stats: TileTensor[
        mut=True,
        .uint32,
        ExpertUsageStatsLayoutType,
        MutAnyOrigin,
        Engine=ExpertUsageStatsEngine,
    ],
    topk_ids: TileTensor[
        input_type, TopkIdsLayoutType, ImmAnyOrigin, Engine=TopkIdsEngine
    ],
    scales_offset_p: Optional[MutPointer[UInt32, MutAnyOrigin]],
    expert_offset: Int32,
    local_experts: Int32,
    slot_weights_in_p: Optional[MutPointer[Float32, MutAnyOrigin]],
    slot_token_p: Optional[MutPointer[Int32, MutAnyOrigin]],
    slot_weight_p: Optional[MutPointer[Float32, MutAnyOrigin]],
    scale_slot_p: Optional[MutPointer[Int32, MutAnyOrigin]],
    scale_rows: Int32,
):
    """Builds MoE routing indices in one CTA using a block-wide scan.

    Groups tokens by their assigned expert so downstream kernels such as
    grouped matmul can process each expert's tokens contiguously. Every expert
    in `[0, num_experts)` gets a slot, including ones with zero tokens;
    `expert_usage_stats` holds the largest per-expert token count and
    `num_experts`.

    Groups come in ascending expert id, except as described below. Token
    order within a group follows the shared cursor. Neither order is
    load-bearing. Consumers pair `expert_start_indices[g]` and `[g + 1]` with
    `expert_ids[g]`, and invert through `restore_token_order`.

    Without `slot_layout`, and with fewer token slots than groups before the
    last one, the experts with tokens come first, in ascending id. The
    experts without tokens come
    next, in any order. These empty groups start where the last group
    starts, so a grouped GEMM can skip from the first of them to the last
    group. The last group keeps its index, so a caller can use it to collect
    the slots it does not compute. Token positions do not change.

    With `slot_layout`, the kernel also writes what a grouped GEMM over the
    sorted slots reads besides the CSR (see `moe_create_indices_with_slots`):
    ids are first mapped to local groups, and each sorted slot's source row
    and weight, plus every scale row's source slot, are written alongside.
    """
    comptime assert token_expert_order.flat_rank == 1
    comptime assert expert_start_indices.flat_rank == 1
    comptime assert restore_token_order.flat_rank == 1
    comptime assert expert_ids.flat_rank == 1
    comptime assert expert_usage_stats.flat_rank == 1
    comptime assert topk_ids.flat_rank == 1

    comptime atomic_scope = _cta_atomic_scope()
    # Per-chunk group starts (and, past the chunk, the aligned grand total)
    # for the scale-row pass; one entry when that pass is compiled out.
    comptime slot_smem = block_threads + 1 if slot_layout else 1
    # The count of non-empty groups before the last one, then the last
    # group's token start and scale offset. The empty groups use them.
    comptime total_smem = 1 if slot_layout else 3

    var total_tokens = Int(topk_ids.dim(0))
    var num_experts = Int(expert_ids.dim(0))
    var tid = thread_idx.x

    var counts = tensor_alloc[.uint32, address_space=.shared](
        row_major[block_threads]()
    )
    var group_start = tensor_alloc[.uint32, address_space=.shared](
        row_major[slot_smem]()
    )
    var group_aligned = tensor_alloc[.uint32, address_space=.shared](
        row_major[slot_smem]()
    )
    var totals = tensor_alloc[.uint32, address_space=.shared](
        row_major[total_smem]()
    )
    var sorted_groups = num_experts - 1
    var compact = total_tokens < sorted_groups
    var nonempty_carry = UInt32(0)

    # Tokens, and aligned scale slots, placed by the preceding expert chunks.
    var token_carry = UInt32(0)
    var scale_carry = UInt32(0)
    var max_count = UInt32(0)

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        for base in range(0, num_experts, block_threads):
            var chunk_experts = min(block_threads, num_experts - base)
            var expert = base + tid

            counts[tid] = 0
            barrier()

            # Counts commute, so increment order does not matter.
            # Block scope and relaxed are load-bearing: the default is system
            # scope and sequentially consistent, which fences every increment
            # and costs about 5x. The barrier below is what publishes these
            # counts to their readers. That holds on NVIDIA, where the barrier
            # fences shared memory; on AMD it rests on the backend emitting
            # s_waitcnt lgkmcnt(0) ahead of s_barrier.
            for i in range(tid, total_tokens, block_threads):
                var e = (
                    _slot_group[slot_layout](
                        Int(topk_ids[i]), Int(expert_offset), Int(local_experts)
                    )
                    - base
                )
                if e < 0 or e >= chunk_experts:
                    continue
                _ = Atomic[UInt32, scope=atomic_scope].fetch_add[
                    ordering=.relaxed
                ](counts.unsafe_ptr().unsafe_offset(e), UInt32(1))
            barrier()

            var count_val = counts[tid]
            var aligned_val = align_up(count_val, _scale_alignment)

            # These collectives do not leave the block synchronized, so each needs
            # a barrier before the next reuses its scratch.
            var g_offset = token_carry + block.prefix_sum[
                block_size=block_threads, exclusive=True
            ](count_val)
            barrier()

            var aligned_g_offset = scale_carry + block.prefix_sum[
                block_size=block_threads, exclusive=True
            ](aligned_val)
            barrier()

            # broadcast=False leaves the reduced value in warp 0 lane 0 only,
            # which is why expert_usage_stats[0] is written from tid 0 below. That
            # output sizes downstream grouped-matmul work, so if the primitive ever
            # changes which thread holds the result, that write has to follow.
            max_count = max(
                max_count,
                block.max[block_size=block_threads, broadcast=False](count_val),
            )

            var nonempty = UInt32(0)
            var nonempty_rank = UInt32(0)
            comptime if not slot_layout:
                if compact:
                    if count_val > 0 and expert < sorted_groups:
                        nonempty = 1
                    nonempty_rank = nonempty_carry + block.prefix_sum[
                        block_size=block_threads, exclusive=True
                    ](nonempty)
                    if tid == block_threads - 1:
                        totals[0] = nonempty_rank + nonempty
                    if expert == sorted_groups:
                        totals[1] = g_offset
                        totals[2] = (
                            aligned_g_offset // _scale_alignment
                            - g_offset // _scale_alignment
                        )

            if expert < num_experts:
                var group = expert
                var write_start = True
                comptime if not slot_layout:
                    if compact and expert < sorted_groups:
                        if nonempty == 1:
                            group = Int(nonempty_rank)
                        else:
                            # Empty groups fill from the back, so they need no
                            # count from a later chunk. Their starts are
                            # written after the last chunk.
                            group = (
                                sorted_groups
                                - 1
                                - (expert - Int(nonempty_rank))
                            )
                            write_start = False
                expert_ids[group] = Int32(expert)
                if write_start:
                    expert_start_indices[group] = g_offset
                    if case .some(scales_offset) = scales_offset_p:
                        scales_offset.unsafe_offset(group)[] = (
                            aligned_g_offset // _scale_alignment
                            - g_offset // _scale_alignment
                        )

            if expert == num_experts - 1:
                # Last expert's exclusive prefix plus its own count is the grand
                # total: the final `expert_start_indices` entry.
                expert_start_indices[num_experts] = g_offset + count_val
                comptime if slot_layout:
                    group_aligned[block_threads] = (
                        aligned_g_offset + aligned_val
                    )

            # The last thread's exclusive prefix plus its own count is the chunk
            # total. Only another chunk needs it, so a single chunk pays nothing.
            # A block collective does not leave the block synchronized and its
            # scratch is private to the primitive, so every pair of them gets a
            # barrier between. That is what the three here are for.
            if base + block_threads < num_experts:
                barrier()
                comptime if not slot_layout:
                    if compact:
                        nonempty_carry = totals[0]
                token_carry = block.broadcast[block_size=block_threads](
                    g_offset + count_val, src_thread=block_threads - 1
                )
                barrier()
                scale_carry = block.broadcast[block_size=block_threads](
                    aligned_g_offset + aligned_val, src_thread=block_threads - 1
                )
                barrier()

            # Reuse `counts` as the scatter cursor: seed each slot with its own
            # start offset, then atomically claim positions from it.
            counts[tid] = g_offset
            comptime if slot_layout:
                group_start[tid] = g_offset
                group_aligned[tid] = aligned_g_offset
            barrier()

            for i in range(tid, total_tokens, block_threads):
                var e = (
                    _slot_group[slot_layout](
                        Int(topk_ids[i]), Int(expert_offset), Int(local_experts)
                    )
                    - base
                )
                if e < 0 or e >= chunk_experts:
                    # An id outside [0, num_experts) lands in no chunk, so
                    # the scatter never writes the pair's restore entry; pin
                    # it to the out-of-range sentinel instead of leaving it
                    # uninitialized. An id inside another chunk's range takes
                    # its real position there.
                    if e + base < 0 or e + base >= num_experts:
                        restore_token_order[i] = UInt32(total_tokens).cast[
                            restore_type
                        ]()
                    continue
                var pos = Atomic[UInt32, scope=atomic_scope].fetch_add[
                    ordering=.relaxed
                ](counts.unsafe_ptr().unsafe_offset(e), UInt32(1))
                token_expert_order[pos] = UInt32(i)
                restore_token_order[i] = pos.cast[restore_type]()
                comptime if slot_layout:
                    slot_token_p.unsafe_value().unsafe_offset(pos)[] = Int32(
                        i // slot_stride
                    )
                    slot_weight_p.unsafe_value().unsafe_offset(
                        pos
                    )[] = slot_weights_in_p.unsafe_value().unsafe_offset(i)[]
            barrier()

            comptime if slot_layout:
                # Scale rows of group g: [group_aligned[g], + align_up(count)).
                # Row r of them holds sorted slot group_start[g] + r while r is
                # below the count; the rest of the tile is never multiplied into
                # a stored row and holds slot 0. A warp per group keeps the
                # stores coalesced; `counts` now holds each group's end.
                comptime warps = block_threads // WARP_SIZE
                var lane = lane_id()
                for g in range(warp_id(), chunk_experts, warps):
                    var start = group_start[g]
                    var count = counts[g] - start
                    var first = Int(group_aligned[g])
                    var rows = Int(align_up(count, _scale_alignment))
                    for r in range(lane, rows, WARP_SIZE):
                        scale_slot_p.unsafe_value().unsafe_offset(
                            first + r
                        )[] = (
                            Int32(start) + Int32(r) if UInt32(r) < count else 0
                        )
                # The next chunk reseeds `counts` and the group arrays.
                barrier()

        comptime if slot_layout:
            # Rows past the last group's tiles are in no group.
            for r in range(
                Int(group_aligned[block_threads]) + tid,
                Int(scale_rows),
                block_threads,
            ):
                scale_slot_p.unsafe_value().unsafe_offset(r)[] = 0

        comptime if not slot_layout:
            if compact:
                # The empty groups follow the non-empty ones and start where the
                # last group starts.
                for g in range(
                    Int(totals[0]) + tid, sorted_groups, block_threads
                ):
                    expert_start_indices[g] = totals[1]
                    if case .some(scales_offset) = scales_offset_p:
                        scales_offset.unsafe_offset(g)[] = totals[2]

        if tid == 0:
            expert_usage_stats[0] = max_count
            expert_usage_stats[1] = UInt32(num_experts)


# Tokens per CTA of the multi-CTA index builder. Each CTA owns a contiguous
# chunk, so the histogram and scatter kernels see the same token ranges.
comptime _MULTI_CTA_TOKENS_PER_CTA = 512

# Most experts per thread in the multi-CTA path: its histogram and its
# scatter cursors live in shared memory indexed by expert, so one workgroup
# covers `experts_per_thread * block_threads` experts. A launch uses the
# fewest experts per thread that cover its expert count, since each extra
# expert per thread serializes that thread's per-CTA count exchange.
comptime _MULTI_CTA_MAX_EXPERTS_PER_THREAD = 2

# Below this many token slots one CTA's two passes are cheaper than two
# launches plus a per-CTA count exchange.
comptime _MULTI_CTA_MIN_TOKENS = 16384


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_threads))
)
def _moe_histogram_kernel[
    input_type: DType,
    block_threads: Int,
    experts_per_thread: Int,
](
    cta_counts: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    topk_ids: ImmPointer[Scalar[input_type], ImmUnsafeUntrackedOrigin],
    total_tokens_i32: Int32,
    num_experts_i32: Int32,
):
    """Counts, per CTA, how many of its token slots go to each expert.

    CTA `g` owns token slots `[g * _MULTI_CTA_TOKENS_PER_CTA, ...)` and writes
    its histogram to `cta_counts[g * num_experts : (g + 1) * num_experts]`.
    Thread `t` owns experts `t * experts_per_thread + r`, which
    covers more experts than there are threads when it exceeds one.
    """
    comptime atomic_scope = _cta_atomic_scope()
    comptime assert (
        block_threads > 0 and block_threads % WARP_SIZE == 0
    ), "the block scans need whole warps"
    var total_tokens = Int(total_tokens_i32)
    var num_experts = Int(num_experts_i32)
    var tid = thread_idx.x
    var counts = tensor_alloc[.uint32, address_space=.shared](
        row_major[experts_per_thread * block_threads]()
    )
    with PDL[overlap_at_beginning=True]():
        comptime for r in range(experts_per_thread):
            counts[tid * experts_per_thread + r] = 0
        barrier()
        var begin = block_idx.x * _MULTI_CTA_TOKENS_PER_CTA
        var end = min(begin + _MULTI_CTA_TOKENS_PER_CTA, total_tokens)
        for i in range(begin + tid, end, block_threads):
            var e = Int(topk_ids.unsafe_offset(i)[])
            if e < 0 or e >= num_experts:
                continue
            _ = Atomic[UInt32, scope=atomic_scope].fetch_add[ordering=.relaxed](
                counts.unsafe_ptr().unsafe_offset(e), UInt32(1)
            )
        barrier()
        comptime for r in range(experts_per_thread):
            var e = tid * experts_per_thread + r
            if e < num_experts:
                cta_counts.unsafe_offset(
                    block_idx.x * num_experts + e
                )[] = counts[e]


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_threads))
)
def _moe_scatter_kernel[
    input_type: DType,
    block_threads: Int,
    experts_per_thread: Int,
    _scale_alignment: UInt32 = 128,
](
    token_expert_order: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    expert_start_indices: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    restore_token_order: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    expert_ids: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    expert_usage_stats: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    scales_offset_p: Optional[MutPointer[UInt32, MutUnsafeUntrackedOrigin]],
    cta_counts: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    topk_ids: ImmPointer[Scalar[input_type], ImmUnsafeUntrackedOrigin],
    total_tokens_i32: Int32,
    num_experts_i32: Int32,
    num_ctas_i32: Int32,
):
    """Places every token slot at its expert's CSR position.

    Each CTA turns the per-CTA histograms into its own cursors: the expert's
    start (a block scan of the column totals) plus the counts of the CTAs
    before it. CTA 0 also writes the per-expert outputs. As in
    `moe_create_indices_kernel`, the order of slots within an expert follows
    the shared cursor and is not load-bearing.

    Thread `t` owns experts `t * experts_per_thread + r`, so the
    block scans run over per-thread sums and each thread carries the running
    offsets across its own experts.
    """
    comptime atomic_scope = _cta_atomic_scope()
    comptime assert (
        block_threads > 0 and block_threads % WARP_SIZE == 0
    ), "the block scans need whole warps"
    comptime experts = experts_per_thread * block_threads
    var total_tokens = Int(total_tokens_i32)
    var num_experts = Int(num_experts_i32)
    var num_ctas = Int(num_ctas_i32)
    var tid = thread_idx.x
    var counts = tensor_alloc[.uint32, address_space=.shared](
        row_major[experts]()
    )
    var cursor = tensor_alloc[.uint32, address_space=.shared](
        row_major[experts]()
    )
    with PDL[overlap_at_beginning=True]():
        var total = UInt32(0)
        var thread_max = UInt32(0)
        comptime for r in range(experts_per_thread):
            var e = tid * experts_per_thread + r
            var n = UInt32(0)
            var prior = UInt32(0)
            if e < num_experts:
                for c in range(num_ctas):
                    var v = cta_counts.unsafe_offset(c * num_experts + e)[]
                    n += v
                    if c < block_idx.x:
                        prior += v
            counts[e] = n
            # Parked here until the scan gives each expert its launch-wide
            # start, which is what turns this into the CTA's cursor.
            cursor[e] = prior
            total += n
            thread_max = max(thread_max, n)

        var g_offset = block.prefix_sum[
            block_size=block_threads, exclusive=True
        ](total)
        barrier()

        var aligned_g_offset = UInt32(0)
        var max_count = UInt32(0)
        if block_idx.x == 0:
            # The aligned offsets only ever describe the whole launch, so only
            # the CTA that writes them pays for this scan.
            var aligned_total = UInt32(0)
            comptime for r in range(experts_per_thread):
                aligned_total += align_up(
                    counts[tid * experts_per_thread + r],
                    _scale_alignment,
                )
            aligned_g_offset = block.prefix_sum[
                block_size=block_threads, exclusive=True
            ](aligned_total)
            barrier()
            max_count = block.max[block_size=block_threads, broadcast=False](
                thread_max
            )

        var start = g_offset
        var aligned_start = aligned_g_offset
        comptime for r in range(experts_per_thread):
            var e = tid * experts_per_thread + r
            var n = counts[e]
            cursor[e] += start
            if block_idx.x == 0:
                if e < num_experts:
                    expert_ids.unsafe_offset(e)[] = Int32(e)
                    expert_start_indices.unsafe_offset(e)[] = start
                    if case .some(scales_offset) = scales_offset_p:
                        scales_offset.unsafe_offset(e)[] = (
                            aligned_start // _scale_alignment
                            - start // _scale_alignment
                        )
                    if e == num_experts - 1:
                        expert_start_indices.unsafe_offset(num_experts)[] = (
                            start + n
                        )
                aligned_start += align_up(n, _scale_alignment)
            start += n
        if block_idx.x == 0 and tid == 0:
            expert_usage_stats[] = max_count
            expert_usage_stats.unsafe_offset(1)[] = UInt32(num_experts)
        barrier()

        var begin = block_idx.x * _MULTI_CTA_TOKENS_PER_CTA
        var end = min(begin + _MULTI_CTA_TOKENS_PER_CTA, total_tokens)
        for i in range(begin + tid, end, block_threads):
            var e = Int(topk_ids.unsafe_offset(i)[])
            if e < 0 or e >= num_experts:
                # An out-of-range id lands in no expert's CSR range, so the
                # scatter below never writes the pair's restore entry; pin it
                # to the out-of-range sentinel instead of leaving it
                # uninitialized.
                restore_token_order.unsafe_offset(i)[] = UInt32(total_tokens)
                continue
            var pos = Atomic[UInt32, scope=atomic_scope].fetch_add[
                ordering=.relaxed
            ](cursor.unsafe_ptr().unsafe_offset(e), UInt32(1))
            token_expert_order.unsafe_offset(Int(pos))[] = UInt32(i)
            restore_token_order.unsafe_offset(i)[] = pos


@inline(.always)
def moe_create_indices[
    input_type: DType,
    //,
](
    token_expert_order: TileTensor[mut=True, .uint32, ...],
    expert_start_indices: TileTensor[mut=True, .uint32, ...],
    restore_token_order: TileTensor[mut=True, .uint32, ...],
    expert_ids: TileTensor[mut=True, .int32, ...],
    expert_usage_stats: TileTensor[mut=True, .uint32, ...],
    topk_ids: TileTensor[mut=False, input_type, ...],
    context: DeviceContext,
    scales_offset_p: Optional[MutPointer[UInt32, MutAnyOrigin]] = None,
) raises:
    """Launches the MoE index creation kernel on GPU.

    Groups tokens by their assigned expert so that downstream kernels such as
    grouped matmul can process each expert's tokens contiguously. At 16384
    or more token slots, with stride-1 tensors and at most
    `_MULTI_CTA_MAX_EXPERTS_PER_THREAD * block_threads` experts, a histogram
    kernel counts each CTA's slots per expert and a scatter kernel turns the
    per-CTA counts into CSR offsets and places the slots. Otherwise one CTA
    histograms the expert ids in shared memory, scans the histogram into CSR
    offsets, and scatters the tokens.

    Parameters:
        input_type: DType of the topk_ids tensor.

    Args:
        token_expert_order: Output 1D tensor of token indices grouped by expert.
        expert_start_indices: Output 1D tensor of CSR-style start offsets for
            each expert in token_expert_order.
        restore_token_order: Output 1D tensor mapping each token to its new
            position in token_expert_order.
        expert_ids: Output 1D tensor of the expert IDs in output order, one
            slot per expert, in ascending ID. With fewer tokens than experts
            before the last one, the experts with tokens come first. See
            `moe_create_indices_kernel`.
        expert_usage_stats: Output 1D tensor holding the maximum tokens
            assigned to any expert and the expert count.
        topk_ids: Input 1D tensor of expert IDs, one per token.
        context: The device context.
        scales_offset_p: Optional pointer receiving the aligned scale offsets
            for FP8/block-scaled grouped matmul.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Creating MoE indices is only supported on GPU"

    comptime block_threads = (
        _APPLE_BLOCK_THREADS if context.target.is_apple_gpu() else _BLOCK_THREADS
    )

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.create_indices", task_id=Int(context.device().id)
    ):
        var total_tokens = Int(topk_ids.dim(0))
        var num_experts = Int(expert_ids.dim(0))
        # The multi-CTA kernels use flat pointers; strided tensors retain the
        # layout-aware single-CTA path.
        if (
            total_tokens >= _MULTI_CTA_MIN_TOKENS
            and num_experts <= _MULTI_CTA_MAX_EXPERTS_PER_THREAD * block_threads
            and Int(token_expert_order.layout.stride[0]().value()) == 1
            and Int(expert_start_indices.layout.stride[0]().value()) == 1
            and Int(restore_token_order.layout.stride[0]().value()) == 1
            and Int(expert_ids.layout.stride[0]().value()) == 1
            and Int(expert_usage_stats.layout.stride[0]().value()) == 1
            and Int(topk_ids.layout.stride[0]().value()) == 1
        ):
            var num_ctas = ceildiv(total_tokens, _MULTI_CTA_TOKENS_PER_CTA)
            var cta_counts = context.enqueue_create_buffer[.uint32](
                num_ctas * num_experts
            )
            comptime for ept in range(1, _MULTI_CTA_MAX_EXPERTS_PER_THREAD + 1):
                if num_experts <= ept * block_threads:
                    comptime histogram = _moe_histogram_kernel[
                        input_type, block_threads, ept
                    ]
                    context.enqueue_function[histogram](
                        cta_counts.unsafe_ptr(),
                        topk_ids.unsafe_ptr(),
                        Int32(total_tokens),
                        Int32(num_experts),
                        execution_config=pdl_launch_config(
                            grid_dim=num_ctas,
                            block_dim=block_threads,
                            pdl_level=PDLLevel.ON,
                        ),
                    )
                    comptime scatter = _moe_scatter_kernel[
                        input_type, block_threads, ept
                    ]
                    context.enqueue_function[scatter](
                        token_expert_order.unsafe_ptr(),
                        expert_start_indices.unsafe_ptr(),
                        restore_token_order.unsafe_ptr(),
                        expert_ids.unsafe_ptr(),
                        expert_usage_stats.unsafe_ptr(),
                        scales_offset_p,
                        cta_counts.unsafe_ptr(),
                        topk_ids.unsafe_ptr(),
                        Int32(total_tokens),
                        Int32(num_experts),
                        Int32(num_ctas),
                        execution_config=pdl_launch_config(
                            grid_dim=num_ctas,
                            block_dim=block_threads,
                            pdl_level=PDLLevel.ON,
                        ),
                    )
                    return

        comptime kernel = moe_create_indices_kernel[
            input_type,
            DType.uint32,
            token_expert_order.LayoutType,
            expert_start_indices.LayoutType,
            restore_token_order.LayoutType,
            expert_ids.LayoutType,
            expert_usage_stats.LayoutType,
            topk_ids.LayoutType,
            block_threads,
            TokenExpertOrderEngine=token_expert_order.Engine,
            ExpertStartIndicesEngine=expert_start_indices.Engine,
            RestoreTokenOrderEngine=restore_token_order.Engine,
            ExpertIdsEngine=expert_ids.Engine,
            ExpertUsageStatsEngine=expert_usage_stats.Engine,
            TopkIdsEngine=topk_ids.Engine,
        ]

        context.enqueue_function[kernel](
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            topk_ids,
            scales_offset_p,
            Int32(0),
            Int32(0),
            Optional[MutPointer[Float32, MutAnyOrigin]](),
            Optional[MutPointer[Int32, MutAnyOrigin]](),
            Optional[MutPointer[Float32, MutAnyOrigin]](),
            Optional[MutPointer[Int32, MutAnyOrigin]](),
            Int32(0),
            execution_config=pdl_launch_config(
                grid_dim=1,
                block_dim=block_threads,
                pdl_level=PDLLevel.ON,
            ),
        )


@inline(.always)
def moe_create_indices_with_slots[
    input_type: DType,
    //,
    slot_stride: Int,
](
    token_expert_order: TileTensor[mut=True, .uint32, ...],
    expert_start_indices: TileTensor[mut=True, .uint32, ...],
    restore_token_order: TileTensor[mut=True, .int32, ...],
    expert_ids: TileTensor[mut=True, .int32, ...],
    expert_usage_stats: TileTensor[mut=True, .uint32, ...],
    scales_offset_p: MutPointer[UInt32, MutAnyOrigin],
    slot_token_p: MutPointer[Int32, MutAnyOrigin],
    slot_weight_p: MutPointer[Float32, MutAnyOrigin],
    scale_slot_p: MutPointer[Int32, MutAnyOrigin],
    scale_rows: Int,
    topk_ids: TileTensor[mut=False, input_type, ...],
    slot_weights_p: MutPointer[Float32, MutAnyOrigin],
    expert_offset: Int,
    local_experts: Int,
    context: DeviceContext,
) raises:
    """`moe_create_indices` plus the row maps of a slot-packed grouped GEMM.

    For a grouped GEMM that reads the routed slots sorted by group, packed,
    and its A-side scales from 128-row tiles per group located through
    `scales_offset` (the layout of the `with.scales.offset` variant). The
    extra outputs replace the graph ops that would otherwise derive them from
    the CSR, and match them exactly:

    - `slot_token[p] = order[p] // slot_stride`: the token row of sorted slot
      `p`, with `slot_stride` slots per token.
    - `slot_weight[p] = slot_weights[order[p]]`.
    - `scale_slot[r]` for each of `scale_rows` scale rows: with
      `aligned_start` the exclusive prefix sum of the group counts rounded up
      to 128, row `r` in `[aligned_start[g], aligned_start[g + 1])` holds
      sorted slot `start[g] + r - aligned_start[g]` while that is below
      `start[g + 1]`, else 0; rows past `aligned_start[num_experts]` hold 0.

    Ids are mapped to groups first: `id - expert_offset` when that is in
    `[0, local_experts)`, else `local_experts`. With `num_experts ==
    local_experts + 1` that last group gathers the slots of experts held
    elsewhere (expert parallel); with `num_experts == local_experts` and a
    zero offset, ids map to themselves.

    `restore_token_order` is int32 here, as a gather index; the values are the
    same as the uint32 of `moe_create_indices`.

    Parameters:
        input_type: DType of the topk_ids tensor.
        slot_stride: Slots per token (`n_experts_per_tok`).

    Args:
        token_expert_order: As `moe_create_indices`.
        expert_start_indices: As `moe_create_indices`.
        restore_token_order: As `moe_create_indices`, int32.
        expert_ids: As `moe_create_indices`.
        expert_usage_stats: As `moe_create_indices`.
        scales_offset_p: `[num_experts]` aligned scale offsets.
        slot_token_p: `[num_slots]` token row of each sorted slot.
        slot_weight_p: `[num_slots]` weight of each sorted slot.
        scale_slot_p: `[scale_rows]` sorted slot of each scale row.
        scale_rows: Scale rows to fill, at least `aligned_start[num_experts]`
            (`num_slots + 128 * num_experts` always is).
        topk_ids: Input 1D tensor of expert IDs, one per slot.
        slot_weights_p: `[num_slots]` routing weight of each slot, in
            `topk_ids` order.
        expert_offset: Global id of the first local expert.
        local_experts: Experts held locally.
        context: The device context.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Creating MoE indices is only supported on GPU"

    comptime block_threads = (
        _APPLE_BLOCK_THREADS if context.target.is_apple_gpu() else _BLOCK_THREADS
    )

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.create_indices.with_slots", task_id=Int(context.device().id)
    ):
        comptime kernel = moe_create_indices_kernel[
            input_type,
            DType.int32,
            token_expert_order.LayoutType,
            expert_start_indices.LayoutType,
            restore_token_order.LayoutType,
            expert_ids.LayoutType,
            expert_usage_stats.LayoutType,
            topk_ids.LayoutType,
            block_threads,
            slot_layout=True,
            slot_stride=slot_stride,
            TokenExpertOrderEngine=token_expert_order.Engine,
            ExpertStartIndicesEngine=expert_start_indices.Engine,
            RestoreTokenOrderEngine=restore_token_order.Engine,
            ExpertIdsEngine=expert_ids.Engine,
            ExpertUsageStatsEngine=expert_usage_stats.Engine,
            TopkIdsEngine=topk_ids.Engine,
        ]

        context.enqueue_function[kernel](
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            topk_ids,
            Optional(scales_offset_p),
            Int32(expert_offset),
            Int32(local_experts),
            Optional(slot_weights_p),
            Optional(slot_token_p),
            Optional(slot_weight_p),
            Optional(scale_slot_p),
            Int32(scale_rows),
            execution_config=pdl_launch_config(
                grid_dim=1,
                block_dim=block_threads,
                pdl_level=PDLLevel.ON,
            ),
        )


# At decode `moe_finalize` is latency-bound, not bandwidth-bound: what a small
# call costs is its gather's dependent round trips, not its bytes. The generic
# body pays two of them per expert -- the `restore_order` row id, then that row
# of `down` -- so a top-16 call serializes 16 of them. The gather kernel below
# reads a token's whole top-k routing first and issues every row load before
# the first accumulate, so no accumulate waits on a row it does not consume.
#
# A small call also has little work to spread across the CUs, so at few enough
# chunks the launch takes `_FINALIZE_SMALL_BLOCK` threads instead of
# `_FINALIZE_LARGE_BLOCK`, and below two workgroups per CU it halves the vector
# too, which doubles the workgroup count. Past that a thread reads whole
# 16-byte vectors of `down`, as the generic body does.
comptime _FINALIZE_SMALL_BLOCK = 64
comptime _FINALIZE_LARGE_BLOCK = 256
comptime _FINALIZE_SMALL_WORK = 64 * 1024


@inline(.always)
def _moe_finalize_mut_ptr[
    dtype: DType
](
    t: TileTensor[dtype, ...],
) -> MutPointer[
    Scalar[dtype], MutUnsafeUntrackedOrigin
]:
    """The mutable generic-address-space pointer behind a tile tensor.

    The gather kernel takes dense row-major rows, so its launch rebuilds the
    tensors as row-major ones over these pointers rather than carrying the
    caller's layout and engine through the kernel's parameters.
    """
    comptime assert t.is_row_major, "moe.finalize tensors must be row-major"
    return (
        t.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_address_space_cast[.generic]()
    )


@inline(.always)
def _moe_finalize_imm_ptr[
    dtype: DType
](
    t: TileTensor[mut=False, dtype, ...],
) -> ImmPointer[
    Scalar[dtype], ImmUnsafeUntrackedOrigin
]:
    """The immutable generic-address-space pointer behind a tile tensor."""
    comptime assert t.is_row_major, "moe.finalize tensors must be row-major"
    return (
        t.unsafe_ptr()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        .unsafe_address_space_cast[.generic]()
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_threads))
)
@__name(
    t"moe_finalize_gather_{down_type}_{weight_type}_{out_type}_k{topk}_b{block_threads}{'_bounded' if bounded else ''}"
)
def moe_finalize_gather_kernel[
    down_type: DType,
    weight_type: DType,
    out_type: DType,
    OutputLayoutType: TensorLayout,
    DownLayoutType: TensorLayout,
    RestoreOrderLayoutType: TensorLayout,
    RouterWeightLayoutType: TensorLayout,
    ValidRowsLayoutType: TensorLayout,
    topk: Int,
    vec: Int,
    block_threads: Int,
    bounded: Bool,
](
    output: TileTensor[out_type, OutputLayoutType, MutUnsafeUntrackedOrigin],
    down: TileTensor[down_type, DownLayoutType, ImmUnsafeUntrackedOrigin],
    restore_order: TileTensor[
        .uint32, RestoreOrderLayoutType, ImmUnsafeUntrackedOrigin
    ],
    router_weight: TileTensor[
        weight_type, RouterWeightLayoutType, ImmUnsafeUntrackedOrigin
    ],
    valid_rows: TileTensor[
        .uint32, ValidRowsLayoutType, ImmUnsafeUntrackedOrigin
    ],
):
    """Sums one token's top-k `down` rows per thread, top-k known at compile
    time.

    One thread owns `vec` consecutive columns of one token's row: it reads the
    token's `topk` row ids and weights, issues all `topk` row loads, then
    accumulates them in ascending k in fp32. The arithmetic is the per-term
    `acc += f32(down) * f32(weight)` of the generic path, in the same order, so
    a call is bit-identical to it. When `bounded`, a row at or past
    `valid_rows[0]` is neither loaded nor accumulated, as in the generic path.

    Parameters:
        down_type: DType of the permuted expert outputs.
        weight_type: DType of the router weights.
        out_type: DType of the combined output.
        OutputLayoutType: Layout of `output` (row-major).
        DownLayoutType: Layout of `down` (row-major).
        RestoreOrderLayoutType: Layout of `restore_order`.
        RouterWeightLayoutType: Layout of `router_weight`.
        ValidRowsLayoutType: Layout of `valid_rows`.
        topk: `num_experts_per_token`, as a compile-time constant.
        vec: Columns per thread; one vector load of `down` per row.
        block_threads: Threads per workgroup, 64 or 256. It also bounds what the
            register allocator keeps live, which is why the small-token launch
            declares its own 64-thread group.
        bounded: Skip the rows of `down` from `valid_rows[0]` on.

    Args:
        output: `[num_tokens, row_chunks * vec]`, one combined row per token.
        down: `[num_tokens * topk, row_chunks * vec]`, expert-permuted rows.
        restore_order: `[num_tokens * topk]`, token-major index to a `down` row.
        router_weight: `[num_tokens, topk]`, per-(token, expert) weight.
        valid_rows: `[1]` row bound of `down`; read only when `bounded`.
    """
    # The row width comes from the output view rather than a kernel argument:
    # `Int` is not `DevicePassable`, so passing it would force an `Int32`
    # narrowing at the launch and a widening back here.
    var chunks = Int(output.dim(1)) // vec
    var tid = block_idx.x * block_threads + thread_idx.x
    if tid >= Int(output.dim(0)) * chunks:
        return
    var token, chunk = udivmod(tid, chunks)
    var col = chunk * vec

    var rows = Array[UInt32, topk](fill=UInt32(0))
    var weights = Array[SIMD[.float32, 1], topk](fill=SIMD[.float32, 1](0))
    var vals = Array[SIMD[down_type, vec], topk](fill=SIMD[down_type, vec](0))

    with PDL():
        # The token's routing, before anything that depends on it.
        comptime for k in range(topk):
            rows[k] = restore_order[token * topk + k]
        comptime for k in range(topk):
            weights[k] = router_weight.load[width=1]((token, k)).cast[
                .float32
            ]()
        var acc = SIMD[.float32, vec](0)
        # Every row load issues here, ahead of the first accumulate.
        comptime if bounded:
            var bound = valid_rows[0]
            comptime for k in range(topk):
                if rows[k] < bound:
                    vals[k] = down.load[width=vec]((Int(rows[k]), col))
            comptime for k in range(topk):
                if rows[k] < bound:
                    acc += vals[k].cast[.float32]() * weights[k]
        else:
            comptime for k in range(topk):
                vals[k] = down.load[width=vec]((Int(rows[k]), col))
            comptime for k in range(topk):
                acc += vals[k].cast[.float32]() * weights[k]
        output.store((token, col), acc.cast[out_type]())


@inline(.always)
def _moe_finalize_gather[
    down_type: DType,
    weight_type: DType,
    out_type: DType,
    //,
    topk: Int,
    vec: Int,
    small_block: Bool,
    bounded: Bool,
](
    output: TileTensor[mut=True, out_type, ...],
    down: TileTensor[mut=False, down_type, ...],
    restore_order: TileTensor[mut=False, .uint32, ...],
    router_weight: TileTensor[mut=False, weight_type, ...],
    valid_rows: TileTensor[mut=False, .uint32, ...],
    row_chunks: Int,
    context: DeviceContext,
) raises:
    """Launches `moe_finalize_gather_kernel` over the output's row chunks.

    Parameters:
        down_type: DType of the permuted expert outputs.
        weight_type: DType of the router weights.
        out_type: DType of the combined output.
        topk: `num_experts_per_token`, as a compile-time constant.
        vec: Columns per thread; one vector load of `down` per row.
        small_block: Launch `_FINALIZE_SMALL_BLOCK` threads per workgroup
            instead of `_FINALIZE_LARGE_BLOCK`.
        bounded: Skip the rows of `down` from `valid_rows[0]` on.

    Args:
        output: `[num_tokens, row_chunks * vec]`, the combined rows.
        down: `[num_tokens * topk, row_chunks * vec]`, the expert rows.
        restore_order: `[num_tokens * topk]`, token-major index to a `down` row.
        router_weight: `[num_tokens, topk]`, the router weights.
        valid_rows: `[1]` row bound of `down`; read only when `bounded`.
        row_chunks: Vector chunks in a row, `hidden // vec`.
        context: The device context.
    """
    var num_tokens = Int(output.dim(0))
    var hidden = Int(down.dim(1))
    # `Idx[topk]` keeps the routing width out of the runtime layout, so the
    # kernel's `router_weight` row stride stays a compile-time constant.
    var output_rm = TileTensor(
        ptr=_moe_finalize_mut_ptr(output),
        layout=row_major(num_tokens, hidden),
    )
    var down_rm = TileTensor(
        ptr=_moe_finalize_imm_ptr(down),
        layout=row_major(Int(down.dim(0)), hidden),
    )
    var restore_order_rm = TileTensor(
        ptr=_moe_finalize_imm_ptr(restore_order),
        layout=row_major(Int(restore_order.dim(0))),
    )
    var router_weight_rm = TileTensor(
        ptr=_moe_finalize_imm_ptr(router_weight),
        layout=row_major((num_tokens, Idx[topk])),
    )
    var valid_rows_rm = TileTensor(
        ptr=_moe_finalize_imm_ptr(valid_rows), layout=row_major(Idx[1])
    )

    comptime block_threads = (
        _FINALIZE_SMALL_BLOCK if small_block else _FINALIZE_LARGE_BLOCK
    )
    comptime kernel = moe_finalize_gather_kernel[
        down_type,
        weight_type,
        out_type,
        output_rm.LayoutType,
        down_rm.LayoutType,
        restore_order_rm.LayoutType,
        router_weight_rm.LayoutType,
        valid_rows_rm.LayoutType,
        topk,
        vec,
        block_threads,
        bounded,
    ]
    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.finalize.gather", task_id=Int(context.device().id)
    ):
        context.enqueue_function[kernel](
            output_rm,
            down_rm,
            restore_order_rm,
            router_weight_rm,
            valid_rows_rm,
            execution_config=pdl_launch_config(
                grid_dim=(ceildiv(num_tokens * row_chunks, block_threads),),
                block_dim=(block_threads,),
                pdl_level=PDLLevel.ON,
            ),
        )


def moe_finalize[
    down_type: DType,
    weight_type: DType,
    out_type: DType,
    //,
](
    output: TileTensor[mut=True, out_type, ...],
    down: TileTensor[mut=False, down_type, ...],
    restore_order: TileTensor[mut=False, .uint32, ...],
    router_weight: TileTensor[mut=False, weight_type, ...],
    context: DeviceContext,
) raises:
    """Fuses the MoE unpermute gather with the top-k weighted row sum.

    Each output element reads its token's `num_experts_per_token` rows of
    `down` through `restore_order`, scales each by its router weight and
    accumulates in fp32, so the `[num_tokens, num_experts_per_token, hidden]`
    unpermuted tensor never materializes.

    Parameters:
        down_type: DType of the permuted expert outputs.
        weight_type: DType of the router weights.
        out_type: DType of the combined output.

    Args:
        output: One combined row per token. Shape: [num_tokens, hidden].
        down: Expert outputs in expert-permuted (`token_expert_order`) row
            order. Shape: [num_tokens * num_experts_per_token, hidden].
        restore_order: Maps token-major index
            `i = token * num_experts_per_token + k` to its row in `down`.
            Shape: [num_tokens * num_experts_per_token].
        router_weight: Per-(token, expert) routing weight applied before the
            sum. Shape: [num_tokens, num_experts_per_token].
        context: The device context.
    """
    _moe_finalize[bounded=False](
        output, down, restore_order, router_weight, restore_order, context
    )


def moe_finalize_bounded[
    down_type: DType,
    weight_type: DType,
    out_type: DType,
    //,
](
    output: MutTileTensor[out_type, ...],
    down: ImmTileTensor[down_type, ...],
    restore_order: ImmTileTensor[.uint32, ...],
    router_weight: ImmTileTensor[weight_type, ...],
    valid_rows: ImmTileTensor[.uint32, ...],
    context: DeviceContext,
) raises:
    """Runs `moe_finalize` over only the rows of `down` below `valid_rows[0]`.

    A row of `down` at or past the bound adds nothing to its token's sum and
    is never read, so it may hold anything, NaN included. Expert-parallel
    layers sort the slots of experts held on other devices last, past the
    local rows, and the bound drops them without masking `down` first.

    Parameters:
        down_type: DType of the permuted expert outputs.
        weight_type: DType of the router weights.
        out_type: DType of the combined output.

    Args:
        output: As `moe_finalize`.
        down: As `moe_finalize`; rows from `valid_rows[0]` on are ignored.
        restore_order: As `moe_finalize`.
        router_weight: As `moe_finalize`.
        valid_rows: `[1]` count of the leading rows of `down` that count, on
            the device.
        context: The device context.
    """
    _moe_finalize[bounded=True](
        output, down, restore_order, router_weight, valid_rows, context
    )


@inline(.always)
def _moe_finalize[
    down_type: DType,
    weight_type: DType,
    out_type: DType,
    //,
    bounded: Bool,
](
    output: MutTileTensor[out_type, ...],
    down: ImmTileTensor[down_type, ...],
    restore_order: ImmTileTensor[.uint32, ...],
    router_weight: ImmTileTensor[weight_type, ...],
    valid_rows: ImmTileTensor[.uint32, ...],
    context: DeviceContext,
) raises:
    comptime assert (
        context.target.is_gpu()
    ), "MoE finalize is only supported on GPU"

    var num_experts_per_token = Int(router_weight.dim(1))

    @inline(.always)
    def finalize[width: Int, alignment: Int = 1](idx: Coord) {var}:
        var token = Int(idx[0])
        var col = Int(idx[1])
        var acc = SIMD[.float32, width](0)
        for k in range(num_experts_per_token):
            var row = Int(restore_order[token * num_experts_per_token + k])
            comptime if bounded:
                if row >= Int(valid_rows[0]):
                    continue
            var weight = router_weight.load[width=1]((token, k)).cast[
                .float32
            ]()
            acc += down.load[width=width]((row, col)).cast[.float32]() * weight
        output.store((token, col), acc.cast[out_type]())

    comptime simd_width = simd_width_of[down_type, target=context.target]()
    var shape = output.layout.shape_coord()

    # The gather launch: row-major tensors, whole vectors per row, and a top-k
    # it has an instantiation for. Everything else falls through to the generic
    # elementwise body below, which is the only path for a layout whose density
    # this cannot prove, and for every top-k without an instantiation.
    var hidden = Int(down.dim(1))
    comptime gathered = (
        output.is_row_major
        and down.is_row_major
        and restore_order.is_row_major
        and router_weight.is_row_major
        and valid_rows.is_row_major
    )
    # `is_row_major` compares static strides, so a layout with runtime shape and
    # stride satisfies it vacuously. The gather reads rows as `row * hidden`,
    # which is only the caller's addressing when the stride really is dense, so
    # a runtime stride larger than the row width keeps the generic body.
    var dense = (
        Int(output.layout.stride[0]()) == Int(output.dim(1))
        and Int(output.layout.stride[1]()) == 1
        and Int(down.layout.stride[0]()) == hidden
        and Int(down.layout.stride[1]()) == 1
        and Int(restore_order.layout.stride[0]()) == 1
        and Int(router_weight.layout.stride[0]()) == Int(router_weight.dim(1))
        and Int(router_weight.layout.stride[1]()) == 1
    )
    comptime if gathered:
        var num_tokens = Int(output.dim(0))
        if dense and hidden % simd_width == 0 and num_tokens > 0:
            comptime sm_count = context.default_device_info.sm_count
            var row_chunks = hidden // simd_width
            var small_block = num_tokens * row_chunks <= _FINALIZE_SMALL_WORK
            # Fewer than two workgroups per CU leaves each CU one wave, with no
            # second wave to hide a stall. Halving the vector doubles the
            # workgroup count, which measured faster than whole vectors at these
            # token counts.
            comptime narrow = max(1, simd_width // 2)
            var narrow_vec = (
                small_block
                and narrow < simd_width
                and hidden % narrow == 0
                and num_tokens * (hidden // narrow)
                < 2 * _FINALIZE_SMALL_BLOCK * sm_count
            )

            @inline(.always)
            def launch_topk[ntopk: Int]() raises {var}:
                if narrow_vec:
                    _moe_finalize_gather[ntopk, narrow, True, bounded](
                        output,
                        down,
                        restore_order,
                        router_weight,
                        valid_rows,
                        hidden // narrow,
                        context,
                    )
                elif small_block:
                    _moe_finalize_gather[ntopk, simd_width, True, bounded](
                        output,
                        down,
                        restore_order,
                        router_weight,
                        valid_rows,
                        row_chunks,
                        context,
                    )
                else:
                    _moe_finalize_gather[ntopk, simd_width, False, bounded](
                        output,
                        down,
                        restore_order,
                        router_weight,
                        valid_rows,
                        row_chunks,
                        context,
                    )

            match num_experts_per_token:
                case 16:
                    launch_topk[16]()
                    return
                case 8:
                    launch_topk[8]()
                    return
                case 6:
                    launch_topk[6]()
                    return
                case 4:
                    launch_topk[4]()
                    return
                case 2:
                    launch_topk[2]()
                    return
                case _:
                    pass

    # `down` rows are only vector-aligned when the row width is a multiple of
    # `simd_width`; every other shape runs scalar.
    if hidden % simd_width == 0:
        elementwise[simd_width, _trace_description="moe.finalize"](
            finalize, shape, context
        )
    else:
        elementwise[1, _trace_description="moe.finalize"](
            finalize, shape, context
        )


def moe_exit_act_concat[
    dtype: DType,
    simd_width: Int,
    //,
    LatentFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[dtype, width],
    GateUpFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[dtype, width],
](
    output: TileTensor[mut=True, dtype, ...],
    latent_fn: LatentFnType,
    gate_up_fn: GateUpFnType,
    latent_cols: Int,
    half_cols: Int,
    beta: Float32,
    linear_beta: Float32,
    context: DeviceContext,
) raises:
    """Writes a normed latent and a SiTU-and-mul beside each other, one launch.

    The MoE exit reads `[normed latent | shared activation]` as one K axis:
    the routed experts' normed latent followed by the shared expert's
    SiTU-and-mul of its fused `[gate ; up]` projection. Computing the
    activation into its own buffer and concatenating afterwards is two
    launches over tens of KB, so this writes both halves of the destination
    directly -- the latent half as a copy, the shared half activated.

    Parameters:
        dtype: Element type of the destination and of both inputs.
        simd_width: Elements per thread's vector; must divide the latent
            width and the shared half so no vector straddles them.
        LatentFnType: The latent input's load closure.
        GateUpFnType: The `[gate ; up]` input's load closure.

    Args:
        output: `[num_tokens, latent_cols + half_cols]`, the exit GEMM's
            activation.
        latent_fn: Loads `[num_tokens, latent_cols]`, the normed latent.
        gate_up_fn: Loads `[num_tokens, 2 * half_cols]`, the shared expert's
            fused gate/up projection, gate half first.
        latent_cols: Latent width, the output's leading columns.
        half_cols: Shared FFN width, the gate/up input's half width.
        beta: `config.activation_situ_beta`; the gate's tanh scale.
        linear_beta: `config.activation_situ_linear_beta`, or 0 to pass the
            up half through unchanged.
        context: The device context.
    """

    @inline(.always)
    def body[width: Int, alignment: Int = 1](idx: Coord) {var}:
        var col = Int(idx[1])
        if col < latent_cols:
            output.store[width=width](idx, latent_fn[width](idx))
            return
        # The activation is elementwise over the output's trailing columns:
        # gate at j, up at j + half_cols, both of this output element's row.
        var row = Int(idx[0])
        var j = col - latent_cols
        var gate = gate_up_fn[width]((row, j)).cast[.float32]()
        var up = gate_up_fn[width]((row, j + half_cols)).cast[.float32]()
        # `beta * tanh(gate / beta) * sigmoid(gate) * up`, in the operation
        # order of the graph's SiTU chain the exit used to run.
        var situ = beta * tanh(gate / beta)
        situ = situ * sigmoid(gate)
        if linear_beta != 0.0:
            up = linear_beta * tanh(up / linear_beta)
        output.store[width=width](idx, (situ * up).cast[dtype]())

    elementwise[simd_width, _trace_description="moe.exit.act.concat"](
        body, output.layout.shape_coord(), context
    )


# Function to perform warp-level sorting
@inline(.always)
def _warp_bitonic_sort[
    T: DType,
    num_lanes: Int = WARP_SIZE,
    descending: Bool = True,
](_val: TopK_2[T]) -> TopK_2[T]:
    """
    Performs warp-level bitonic sort to sort TopK_2 elements.

    Parameters:
        T: DType - Data type of the values being compared.
        num_lanes: Int - Number of lanes that participate in the reduction.
        descending: Bool - Whether to sort in descending order.

    Arguments:
        _val: TopK_2[T] - TopK_2 value from each thread to be sorted.

    Returns:
        TopK_2[T] - Sorted TopK_2 value across the warp.
    """

    comptime assert num_lanes.is_power_of_two(), "num_lanes must be power of 2"

    @inline(.always)
    def bitonic_sort_step(
        v: TopK_2[T],
        step: UInt32,
        stage: UInt32,
        i: UInt32,
    ) -> TopK_2[T]:
        var partner = TopK_2[T](
            u=warp.shuffle_xor(v.u, step),  # u is the value
            p=Int(warp.shuffle_xor(Int32(v.p), step)),  # p is the index
        )

        var cmp_val = (v.u < partner.u) ^ descending
        # Equal values order by lower index first in either direction, as
        # `topk` does: the fused routers must pick the same expert as the
        # graph top-k when biased scores tie exactly.
        if v.u == partner.u:
            cmp_val = v.p < partner.p

        var merge_direction = pop_count(i & (stage | step)) == 1

        if cmp_val == merge_direction:
            return partner
        else:
            return v

    var val = _val
    # Use modulo so merge direction is consistent across all lane groups
    var i = UInt32(umod(lane_id(), num_lanes))

    comptime for stage_i in range(1, log2_floor(num_lanes) + 1):
        var stage = 1 << stage_i

        comptime for step_i in reversed(range(stage_i)):
            var step = 1 << step_i
            val = bitonic_sort_step(val, UInt32(step), UInt32(stage), i)

    return val


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(
    t"group_limited_router_{scores_type}_{bias_type}_t{num_threads}",
)
def group_limited_router_kernel[
    scores_type: DType,
    bias_type: DType,
    ExpertIndicesLayoutType: TensorLayout,
    ExpertWeightsLayoutType: TensorLayout,
    ExpertScoresLayoutType: TensorLayout,
    ExpertBiasLayoutType: TensorLayout,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_groups: Int,
    topk_group: Int,
    norm_weights: Bool,
    num_threads: Int,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    *,
    ExpertIndicesEngine: TensorEngine,
    ExpertWeightsEngine: TensorEngine,
    ExpertBiasEngine: TensorEngine,
    packed: Bool = False,
](
    expert_indices: TileTensor[
        mut=True,
        .int32,
        ExpertIndicesLayoutType,
        MutAnyOrigin,
        Engine=ExpertIndicesEngine,
    ],
    expert_weights: TileTensor[
        mut=True,
        scores_type,
        ExpertWeightsLayoutType,
        MutAnyOrigin,
        Engine=ExpertWeightsEngine,
    ],
    expert_bias: TileTensor[
        bias_type, ExpertBiasLayoutType, ImmAnyOrigin, Engine=ExpertBiasEngine
    ],
    routed_scaling_factor: Float32,
    packed_p: Optional[
        MutPointer[Scalar[scores_type], MutUnsafeUntrackedOrigin]
    ],
    scores_input_fn: ScoresInputFnType,
):
    """A manually fused MoE router with the group-limited strategy. It divides all
    the experts into `n_groups` groups and then finds the top `topk_group`
    groups with the highest scores. The final experts for each token are
    selected from the experts in the selected groups. The bias will be applied
    to the scores during the selection process, but the final weights will not
    include the bias.

    Parameters:
        scores_type: DType of the routing scores and the output expert
            weights.
        bias_type: DType of the per-expert bias added to scores during
            selection.
        ExpertIndicesLayoutType: `TensorLayout` of the `expert_indices`
            output tensor.
        ExpertWeightsLayoutType: `TensorLayout` of the `expert_weights`
            output tensor.
        ExpertScoresLayoutType: `TensorLayout` of the routing scores.
        ExpertBiasLayoutType: `TensorLayout` of the `expert_bias` input
            tensor.
        n_routed_experts: Total number of routed experts scored per token.
            Also equals the thread count per block.
        n_experts_per_tok: Number of experts selected per token (the top-k
            value).
        n_groups: Number of groups the routed experts are partitioned into.
            `n_routed_experts` must be divisible by this.
        topk_group: Number of highest-scoring groups from which the final
            experts are selected.
        norm_weights: Whether to normalize the selected weights to sum to
            one before applying the scaling factor.
        num_threads: Threads per block; must equal `n_routed_experts` so
            each thread scores one expert.
        ScoresInputFnType: Type of the closure that loads the routing
            scores.
        ExpertIndicesEngine: Storage engine backing the `expert_indices` tile.
        ExpertWeightsEngine: Storage engine backing the `expert_weights` tile.
        ExpertBiasEngine: Storage engine backing the `expert_bias` tile.
        packed: Also write `packed_p`.

    Args:
        expert_indices: Output tensor holding the selected expert index per
            token. Shape `[num_tokens, n_experts_per_tok]`.
        expert_weights: Output tensor holding the routing weight per
            selected expert per token, excluding the bias. Shape
            `[num_tokens, n_experts_per_tok]`.
        expert_bias: Input tensor of per-expert bias added to scores during
            selection but excluded from the final weights. Shape
            `[n_routed_experts]`.
        routed_scaling_factor: Factor multiplied into the final, optionally
            normalized, expert weights.
        packed_p: With `packed`, the `[num_tokens, 2 * n_experts_per_tok]`
            output of each token's ids, as `scores_type`, then its weights.
        scores_input_fn: Closure that loads scores given a
            `(token, expert)` index.
    """
    comptime assert expert_indices.flat_rank == 2
    comptime assert expert_weights.flat_rank == 2
    comptime assert ExpertScoresLayoutType.flat_rank == 2
    comptime assert expert_bias.flat_rank == 1
    comptime assert expert_bias.flat_rank >= 1
    comptime assert ExpertScoresLayoutType.flat_rank >= 2
    comptime assert expert_indices.flat_rank >= 2

    comptime assert (
        ExpertScoresLayoutType.static_shape[1] == n_routed_experts
    ), "expert_scores.static_shape[1] must be equal to n_routed_experts"

    comptime assert (
        expert_indices.static_shape[1] == n_experts_per_tok
    ), "expert_indices.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        expert_weights.static_shape[1] == n_experts_per_tok
    ), "expert_weights.static_shape[1] must be equal to n_experts_per_tok"

    comptime group_size = n_routed_experts // n_groups
    comptime assert (
        WARP_SIZE % group_size == 0
    ), "WARP_SIZE must be divisible by group_size"
    comptime assert (
        topk_group * n_experts_per_tok <= WARP_SIZE
    ), "topk_group * n_experts_per_tok must be less than or equal to WARP_SIZE"

    comptime assert (
        num_threads == n_routed_experts
    ), "num_threads must be equal to n_routed_experts"

    var token_idx = block_idx.x
    var tid = thread_idx.x
    var warp_id = warp_id()

    @__address_space(.shared)
    var shared_mem_storage = Array[
        TopK_2[scores_type], topk_group * n_experts_per_tok
    ](uninitialized=True)
    var shared_mem = shared_mem_storage.unsafe_ptr()
    @__address_space(.shared)
    var selected_group_storage = Array[Int32, topk_group](uninitialized=True)
    var selected_group = selected_group_storage.unsafe_ptr()
    var thread_group_id, tid_in_group = divmod(tid, group_size)

    var thread_expert_bias = expert_bias.load[width=1]((tid,)).cast[
        scores_type
    ]()

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        var thread_expert_score = scores_input_fn[width=1]((token_idx, tid))

        thread_expert_score += thread_expert_bias
        var thd_topk2 = TopK_2(u=thread_expert_score, p=tid)
        var sorted_group = _warp_bitonic_sort[num_lanes=group_size](thd_topk2)

        # In each group, the sum of the first two highest scores is the
        # score for the group. Store the two scores in shared memory.

        if tid_in_group == 0 or tid_in_group == 1:
            shared_mem.unsafe_offset(
                2 * thread_group_id + tid_in_group
            )[] = TopK_2(u=sorted_group.u, p=thread_group_id)
        barrier()

        # The first warp finds the `topk_group` groups with the highest scores.
        if warp_id == 0:
            if tid < n_groups:
                var group_scores = (
                    shared_mem.unsafe_offset(2 * tid)[].u
                    + shared_mem.unsafe_offset(2 * tid + 1)[].u
                )
                thd_topk2 = TopK_2(u=group_scores, p=tid)
            else:
                thd_topk2 = TopK_2[scores_type]()

            var sorted_group_id = _warp_bitonic_sort[num_lanes=n_groups](
                thd_topk2
            )

            if tid < topk_group:
                selected_group.unsafe_offset(tid)[] = Int32(sorted_group_id.p)

        # Check if this group is selected
        barrier()
        var selected_group_smem_offset: Int32 = -1

        comptime for i in range(topk_group):
            if selected_group.unsafe_offset(i)[] == Int32(thread_group_id):
                selected_group_smem_offset = Int32(i * n_experts_per_tok)

        if selected_group_smem_offset >= 0:
            # Store the selected group's top `n_experts_per_tok` experts in
            # shared memory.
            if tid_in_group < n_experts_per_tok:
                shared_mem.unsafe_offset(
                    selected_group_smem_offset + Int32(tid_in_group)
                )[] = sorted_group

        # Now, we use the first warp to find the global top `n_experts_per_tok` experts.
        barrier()
        if warp_id == 0:
            if tid < topk_group * n_experts_per_tok:
                thd_topk2 = shared_mem.unsafe_offset(tid)[]
            else:
                thd_topk2 = TopK_2[scores_type]()

            var global_topk_result = _warp_bitonic_sort[
                num_lanes=topk_group * n_experts_per_tok
            ](thd_topk2)

            var weights_sum: Scalar[scores_type] = 0
            var original_weight: Scalar[scores_type] = 0

            if tid < n_experts_per_tok:
                # We need to subtract the expert bias from the weight to get the original score.
                # This global load shouldn't be a problem since the expert bias is likely to be cached in L1.
                original_weight = (
                    global_topk_result.u
                    - expert_bias.load[width=1](
                        Coord(global_topk_result.p)
                    ).cast[scores_type]()
                )

            weights_sum = warp.lane_group_sum[num_lanes=n_experts_per_tok](
                original_weight
            )

            comptime if norm_weights:
                original_weight /= weights_sum

            original_weight *= Scalar[scores_type](routed_scaling_factor)

            if tid < n_experts_per_tok:
                var selected = Int32(global_topk_result.p)
                expert_indices.store((token_idx, tid), selected)
                expert_weights[token_idx, tid] = original_weight
                comptime if packed:
                    var out = packed_p.unsafe_value()
                    var row = Int(token_idx) * 2 * n_experts_per_tok
                    out.unsafe_offset(row + Int(tid))[] = selected.cast[
                        scores_type
                    ]()
                    out.unsafe_offset(
                        row + n_experts_per_tok + Int(tid)
                    )[] = original_weight


@inline(.always)
def router_group_limited[
    scores_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_groups: Int,
    topk_group: Int,
    norm_weights: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    expert_scores: TileTensor[mut=False, scores_type, ...],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """
    A manually fused MoE router with the group-limited strategy.

    Reference: https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L566.

    Parameters:
        scores_type: The data type of the scores and the output weights.
        bias_type: The data type of the expert bias.
        n_routed_experts: The number of experts to route to.
        n_experts_per_tok: The number of experts to be selected per token.
        n_groups: The number of expert groups.
        topk_group: The number of expert groups to be selected per token.
        norm_weights: Whether to normalize the selected weights.

    Inputs:
        expert_indices: The indices of the routed experts for each token.
            Shape: [num_tokens, num_experts_per_tok].
        expert_weights: The weights of the routed experts for each token.
            Shape: [num_tokens, num_experts_per_tok].
        expert_scores: The scores for each expert for each token. Shape:
            [num_tokens, n_routed_experts].
        expert_bias: The bias for each expert. Shape: [n_routed_experts].
        routed_scaling_factor: The scaling factor for the routed expert weights.
        context: The device context.
    """

    def load_scores[
        width: Int
    ](coords: Coord) {var expert_scores} -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-scores lambda contract is rank 2"
        return expert_scores.load[width=width](coords)

    router_group_limited[
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        n_groups=n_groups,
        topk_group=topk_group,
        norm_weights=norm_weights,
    ](
        expert_indices,
        expert_weights,
        expert_scores.layout,
        load_scores,
        expert_bias,
        routed_scaling_factor,
        context,
    )


def router_group_limited[
    scores_type: DType,
    bias_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_groups: Int,
    topk_group: Int,
    norm_weights: Bool,
    packed: Bool = False,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    scores_layout: Some[TensorLayout],
    scores_input_fn: ScoresInputFnType,
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
    packed_p: Optional[
        MutPointer[Scalar[scores_type], MutUnsafeUntrackedOrigin]
    ] = None,
) raises:
    """
    A manually fused MoE router with the group-limited strategy.

    Reference: https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L566.

    Parameters:
        scores_type: The data type of the scores and the output weights.
        bias_type: The data type of the expert bias.
        ScoresInputFnType: Type of the closure that loads the routing
            scores (inferred).
        n_routed_experts: The number of experts to route to.
        n_experts_per_tok: The number of experts to be selected per token.
        n_groups: The number of expert groups.
        topk_group: The number of expert groups to be selected per token.
        norm_weights: Whether to normalize the selected weights.
        packed: Also write `packed_p`.

    Inputs:
        expert_indices: The indices of the routed experts for each token.
            Shape: [num_tokens, num_experts_per_tok].
        expert_weights: The weights of the routed experts for each token.
            Shape: [num_tokens, num_experts_per_tok].
        scores_layout: Layout of the routing scores. Shape:
            [num_tokens, n_routed_experts].
        scores_input_fn: Closure that loads the score at a
            `[token, expert]` coordinate. It runs on the device, so it
            must copy what it captures.
        expert_bias: The bias for each expert. Shape: [n_routed_experts].
        routed_scaling_factor: The scaling factor for the routed expert weights.
        context: The device context.
        packed_p: With `packed`, the `[num_tokens, 2 * n_experts_per_tok]`
            output of each token's ids, as `scores_type`, then its weights.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Group limited MoE router is only supported on GPU"

    var num_tokens = Int(scores_layout.shape[0]())
    if num_tokens == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.router_group_limited", task_id=Int(gpu_ctx.device().id)
    ):
        comptime num_threads = n_routed_experts
        comptime hw_info = gpu_ctx.default_device_info
        comptime blocks_per_sm = hw_info.threads_per_multiprocessor // num_threads

        comptime num_sms = hw_info.sm_count

        comptime kernel = group_limited_router_kernel[
            scores_type,
            bias_type,
            expert_indices.LayoutType,
            expert_weights.LayoutType,
            type_of(scores_layout),
            expert_bias.LayoutType,
            n_routed_experts,
            n_experts_per_tok,
            n_groups,
            topk_group,
            norm_weights,
            num_threads,
            ScoresInputFnType=ScoresInputFnType,
            ExpertIndicesEngine=expert_indices.Engine,
            ExpertWeightsEngine=expert_weights.Engine,
            ExpertBiasEngine=expert_bias.Engine,
            packed=packed,
        ]

        gpu_ctx.enqueue_function[kernel](
            expert_indices,
            expert_weights,
            expert_bias,
            routed_scaling_factor,
            packed_p,
            execution_config=pdl_launch_config(
                grid_dim=num_tokens,
                block_dim=num_threads,
                pdl_level=PDLLevel.ON,
            ),
            host_args=(scores_input_fn,),
        )


@inline(.always)
def _block_top_k[
    scores_type: DType,
    //,
    n_experts_per_tok: Int,
    num_threads: Int,
](biased_score: Scalar[scores_type]) -> TopK_2[scores_type]:
    """Selects a block's top `n_experts_per_tok` scores by warp-bitonic sort.

    One score per thread, `num_threads` per block. Runs in 2 or 3 phases
    depending on WARP_SIZE: each warp sorts its own lanes and keeps its top
    `n_experts_per_tok` (phase 1), the survivors are re-sorted down to one
    warp's worth (phase 2, eliminated at compile time when phase 1 already
    fits in one warp, as it does on AMD's 64-lane wavefronts), and warp 0
    sorts those to the global top k (phase 3).

    All threads must call this: it barriers between phases. Ties break by
    lower index, per `_warp_bitonic_sort`. A NaN score ranks as -inf. Padding
    entries are -inf at index `num_threads`, so they lose every tie, including
    one with a -inf score.

    Parameters:
        scores_type: DType of the scores being ranked.
        n_experts_per_tok: Number of winners to select.
        num_threads: Threads per block; also the number of scores ranked.

    Args:
        biased_score: This thread's score.

    Returns:
        In warp 0, lane `i < n_experts_per_tok` holds the `i`th-largest score
        and its originating thread index. Every other lane and warp gets an
        unspecified value.
    """
    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "num_threads must be a whole number of warps"

    # Phase 1 produces num_warps × n_experts_per_tok survivors:
    comptime num_warps = num_threads // WARP_SIZE
    comptime phase1_candidates = num_warps * n_experts_per_tok

    # Phase 2 spreads the phase-1 survivors over ceil(ph1/WARP_SIZE) warps,
    # each sorting a full warp:
    comptime num_phase2_warps = ceildiv(phase1_candidates, WARP_SIZE)
    comptime phase2_candidates = num_phase2_warps * n_experts_per_tok

    # A 64-lane wavefront fits more survivors per warp, so phase 1 can
    # already leave one warp's worth and phase 2 drops out entirely.
    comptime skip_phase2 = (num_phase2_warps == 1)
    # Phase 3 takes ph2_candidates padded up to WARP_SIZE.
    comptime assert (
        phase2_candidates <= WARP_SIZE
    ), "phase2_candidates must be less than or equal to WARP_SIZE"

    comptime if skip_phase2:
        # When skipping phase 2, warp 0 reads directly from smem_phase1.
        # Requires phase1_candidates to fit within one warp.
        comptime assert (
            phase1_candidates <= WARP_SIZE
        ), "phase1_candidates exceeds WARP_SIZE, cannot skip phase 2"

    comptime total_smem = phase1_candidates if skip_phase2 else (
        phase1_candidates + phase2_candidates
    )

    var tid = thread_idx.x
    var warp_id = warp_id()
    var lane_id = lane_id()

    @__address_space(.shared)
    var shared_mem_storage = Array[TopK_2[scores_type], total_smem](
        uninitialized=True
    )
    var shared_mem = shared_mem_storage.unsafe_ptr()

    var shared_mem_phase1 = shared_mem
    var shared_mem_phase2 = shared_mem.unsafe_offset(phase1_candidates)

    var padding = TopK_2(u=min_or_neg_inf[scores_type](), p=num_threads)

    # A NaN has no order, so the sort could rank padding, whose index is past
    # the last score, among the winners.
    var score = biased_score
    if isnan(score):
        score = min_or_neg_inf[scores_type]()
    var val = TopK_2(u=score, p=tid)
    var sorted_val = _warp_bitonic_sort[num_lanes=WARP_SIZE](val)

    if lane_id < n_experts_per_tok:
        shared_mem_phase1.unsafe_offset(
            warp_id * n_experts_per_tok + lane_id
        )[] = sorted_val

    barrier()

    comptime if not skip_phase2:
        var val2: TopK_2[scores_type]
        # Sequential read: warp W reads the contiguous WARP_SIZE-wide slice
        # of smem_phase1 starting at W*WARP_SIZE, so no bank conflicts. The
        # `tid < phase1_candidates` guard matters whenever phase1_candidates
        # is not a whole number of warps -- 160 routed experts with k=8
        # leaves 40 survivors across 2 phase-2 warps -- since without it the
        # trailing lanes would read past shared_mem_phase1 into
        # shared_mem_phase2's backing memory, which nothing has written yet.
        if warp_id < num_phase2_warps and tid < phase1_candidates:
            val2 = shared_mem_phase1.unsafe_offset(tid)[]
        else:
            val2 = padding

        var sorted_val2 = _warp_bitonic_sort[num_lanes=WARP_SIZE](val2)

        if warp_id < num_phase2_warps and lane_id < n_experts_per_tok:
            shared_mem_phase2.unsafe_offset(
                warp_id * n_experts_per_tok + lane_id
            )[] = sorted_val2

        barrier()

    var winners = TopK_2[scores_type]()
    if warp_id == 0:
        var val3: TopK_2[scores_type]

        comptime if skip_phase2:
            # Wide-wavefront path: warp 0 reads the phase-1 survivors.
            if lane_id < phase1_candidates:
                val3 = shared_mem_phase1.unsafe_offset(lane_id)[]
            else:
                val3 = padding
        else:
            # Narrow-warp path: warp 0 reads the phase-2 survivors.
            if lane_id < phase2_candidates:
                val3 = shared_mem_phase2.unsafe_offset(lane_id)[]
            else:
                val3 = padding

        winners = _warp_bitonic_sort[num_lanes=WARP_SIZE](val3)

    return winners


@inline(.always)
def _warp_min_u32(val: UInt32) -> UInt32:
    """Returns the warp-wide minimum of `val` on every lane.

    The stdlib reduces integers with a shuffle butterfly. NVIDIA GPUs do it
    in one `redux` instruction.
    """
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "redux.sync.min.u32 $0, $1, $2;",
            UInt32,
            constraints="=r,r,i",
            has_side_effect=True,
        ](val, Int32(-1))
    return warp.min(val)


@inline(.always)
def _sort_by_key_desc[
    dtype: DType, n: Int, //
](
    mut key: Array[Scalar[dtype], n],
    mut idx: Array[Int32, n],
    mut val: Array[Scalar[dtype], n],
):
    """Sorts the three arrays by `key`, high first, ties to the lower `idx`.

    Batcher's odd-even merge network over `n` padded to a power of two. A
    pair that reaches into the padding is dropped: the padding sorts last,
    so the pair is already in order.
    """
    comptime size = next_power_of_two(n)
    comptime for lp in range(6):
        comptime p = 1 << lp
        comptime if p < size:
            comptime for lk in range(lp + 1):
                comptime k = p >> lk
                comptime for j in range(k % p, size - k, 2 * k):
                    comptime for i in range(min(k, size - j - k)):
                        comptime a = i + j
                        comptime b = i + j + k
                        comptime if a // (2 * p) == b // (2 * p) and b < n:
                            var swap = key[b] > key[a] or (
                                key[b] == key[a] and idx[b] < idx[a]
                            )
                            var ka, kb = key[a], key[b]
                            var ia, ib = idx[a], idx[b]
                            var va, vb = val[a], val[b]
                            key[a] = kb if swap else ka
                            key[b] = ka if swap else kb
                            idx[a] = ib if swap else ia
                            idx[b] = ia if swap else ib
                            val[a] = vb if swap else va
                            val[b] = va if swap else vb


@always_inline
def _warp_row_softmax[
    dtype: DType, width: Int
](v: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Softmaxes the row a warp holds, `width` adjacent elements a lane.

    The steps and their order are those of the two rowwise launches a graph
    softmax lowers to (`reduce.max`, `sub`, `exp`; then `reduce.sum` and a
    multiply by the reciprocal of the sum), so a router that fuses this reads
    the same scores bit for bit.
    """
    comptime assert dtype.is_floating_point(), "softmax needs a float"
    var peak = warp.max(v.reduce_max())
    var e = exp(v - peak)
    var total = warp.sum(e.reduce_add())
    return e * (Scalar[dtype](1) / total)


@always_inline
def route_token_single_group[
    scores_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    BiasInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    sigmoid_scores: Bool = False,
    softmax_scores: Bool = False,
](
    lane: Int,
    token_idx: Int,
    routed_scaling_factor: Float32,
    scores_input_fn: ScoresInputFnType,
    bias_input_fn: BiasInputFnType,
) -> Tuple[Int32, Scalar[scores_type]]:
    """Routes one token on one warp, all of whose lanes call it.

    Lane `r` of the first `n_experts_per_tok` returns the id of the token's
    `r`-th expert and its weight; the other lanes return a zero weight. The
    router kernel and its Moka component
    (`Kernels/moka/kernels/moka_moe/router_softmax_plan.mojo`) both call
    this.
    """
    # A lane loads `vec` adjacent experts a step, so the warp reads one
    # contiguous span of `vec * WARP_SIZE` experts a step.
    comptime vec = 4 if n_routed_experts % (4 * WARP_SIZE) == 0 else (
        2 if n_routed_experts % (2 * WARP_SIZE) == 0 else 1
    )
    comptime span = vec * WARP_SIZE
    comptime steps = ceildiv(n_routed_experts, span)
    comptime experts_per_lane = steps * vec
    comptime assert experts_per_lane <= 32, "a lane holds at most 32 experts"

    comptime no_expert = Int32(n_routed_experts)
    comptime dead = min_or_neg_inf[scores_type]()

    # Lanes past n_experts_per_tok hold zero weight, so the sum can span the
    # next power of two.
    comptime sum_lanes = next_power_of_two(n_experts_per_tok)

    comptime assert not (
        sigmoid_scores and softmax_scores
    ), "the scores take a sigmoid or a softmax, not both"
    comptime assert not softmax_scores or (
        steps == 1 and span == n_routed_experts
    ), "the fused softmax needs a row of exactly one warp step"

    var selected: Int32
    var weight: Scalar[scores_type]
    var key = Array[Scalar[scores_type], experts_per_lane](fill=dead)
    var expert = Array[Int32, experts_per_lane](fill=no_expert)
    var score = Array[Scalar[scores_type], experts_per_lane](fill=0)
    comptime if sigmoid_scores:
        # A sigmoid's division between loads holds each later load
        # behind it, so every load issues before the first sigmoid.
        var logit = Array[SIMD[scores_type, vec], steps](fill=0)
        var bias = Array[SIMD[scores_type, vec], steps](fill=0)
        comptime for s in range(steps):
            var first = s * span + lane * vec
            comptime full = (s + 1) * span <= n_routed_experts
            comptime assert full or vec == 1, "only a scalar step is partial"
            if full or first < n_routed_experts:
                logit[s] = scores_input_fn[width=vec]((token_idx, first))
                bias[s] = bias_input_fn[width=vec]((token_idx, first))
        comptime for s in range(steps):
            var first = s * span + lane * vec
            comptime full = (s + 1) * span <= n_routed_experts
            if full or first < n_routed_experts:
                var v = sigmoid(logit[s])
                var c = v + bias[s]
                comptime for i in range(vec):
                    score[s * vec + i] = v[i]
                    expert[s * vec + i] = Int32(first + i)
                    # A NaN would fail every comparison of the warp max.
                    if c[i] == c[i]:
                        key[s * vec + i] = c[i]
    else:
        comptime for s in range(steps):
            var first = s * span + lane * vec
            # Full steps load without a guard, so all of a token's loads
            # issue before the first compare.
            comptime if (s + 1) * span <= n_routed_experts:
                var v = scores_input_fn[width=vec]((token_idx, first))
                comptime if softmax_scores:
                    v = _warp_row_softmax[scores_type, vec](v)
                var c = v + bias_input_fn[width=vec]((token_idx, first))
                comptime for i in range(vec):
                    score[s * vec + i] = v[i]
                    expert[s * vec + i] = Int32(first + i)
                    # A NaN would fail every comparison of the warp max.
                    if c[i] == c[i]:
                        key[s * vec + i] = c[i]
            else:
                comptime assert vec == 1, "only a scalar step is partial"
                if first < n_routed_experts:
                    score[s] = scores_input_fn[width=1]((token_idx, first))
                    expert[s] = Int32(first)
                    var c = score[s] + bias_input_fn[width=1](
                        (token_idx, first)
                    )
                    if c == c:
                        key[s] = c

    # Sorted once, so a round only reads each lane's head.
    _sort_by_key_desc(key, expert, score)

    # A lane gives up at most one head a round, so only its first
    # `heads` sorted experts can win.
    comptime heads = min(n_experts_per_tok, experts_per_lane)
    selected = Int32(0)
    var won = Array[Scalar[scores_type], n_experts_per_tok](fill=0)
    var owners = Array[UInt32, n_experts_per_tok](fill=0)
    comptime for r in range(n_experts_per_tok):
        var top = warp.lane_group_max[num_lanes=WARP_SIZE](key[0])
        var winner = _warp_min_u32(
            UInt32(expert[0]) if key[0] == top else UInt32(no_expert)
        )
        var mine = UInt32(expert[0]) == winner
        won[r] = score[0]
        owners[r] = (winner % UInt32(span)) // UInt32(vec)
        if lane == r:
            selected = Int32(winner)
        comptime for i in range(heads - 1):
            key[i] = key[i + 1] if mine else key[i]
            expert[i] = expert[i + 1] if mine else expert[i]
            score[i] = score[i + 1] if mine else score[i]
        if mine:
            key[heads - 1] = dead
            expert[heads - 1] = no_expert

    # Off the rounds' dependence chain: each winner's unbiased score
    # comes from the lane that held it.
    weight = Scalar[scores_type](0)
    comptime for r in range(n_experts_per_tok):
        var w = warp.shuffle_idx(won[r], owners[r])
        if lane == r:
            weight = w

    var weights_sum = warp.lane_group_sum[num_lanes=sum_lanes](weight)

    # An all-zero selection keeps zero weights rather than 0 / 0.
    comptime if norm_weights:
        if weights_sum != 0:
            weight /= weights_sum

    weight *= Scalar[scores_type](routed_scaling_factor)
    return (selected, weight)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"single_group_router_{scores_type}_t{num_threads}")
def single_group_router_kernel[
    scores_type: DType,
    ExpertIndicesLayoutType: TensorLayout,
    ExpertWeightsLayoutType: TensorLayout,
    ExpertScoresLayoutType: TensorLayout,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    num_threads: Int,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    BiasInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    *,
    ExpertIndicesEngine: TensorEngine,
    ExpertWeightsEngine: TensorEngine,
    packed: Bool = False,
    sigmoid_scores: Bool = False,
    softmax_scores: Bool = False,
](
    expert_indices: TileTensor[
        mut=True,
        .int32,
        ExpertIndicesLayoutType,
        MutAnyOrigin,
        Engine=ExpertIndicesEngine,
    ],
    expert_weights: TileTensor[
        mut=True,
        scores_type,
        ExpertWeightsLayoutType,
        MutAnyOrigin,
        Engine=ExpertWeightsEngine,
    ],
    num_tokens: Int32,
    routed_scaling_factor: Float32,
    packed_p: Optional[MutPointer[Scalar[scores_type], MutAnyOrigin]],
    scores_input_fn: ScoresInputFnType,
    bias_input_fn: BiasInputFnType,
):
    """Single-group MoE router kernel. One warp per token.

    Fuses: corrected = scores + bias → top-k selection → weight = the
    selected scores → optional normalize → scale. Each lane holds a few
    adjacent experts of every warp-wide span, and each of the
    `n_experts_per_tok` rounds takes the warp's largest corrected score,
    ties to the lower expert.
    Scores and the selection bias are read only through `scores_input_fn`
    and `bias_input_fn`, closures that load the value at a
    `(token, expert)` index, so the bias may differ per token.
    With `packed`, each token's ids, as `scores_type`, then its weights
    are also written to its `[2 * n_experts_per_tok]` row of `packed_p`.
    With `sigmoid_scores`, `scores_input_fn` returns logits and the kernel
    takes their sigmoid after issuing all of a token's loads.
    With `softmax_scores`, `scores_input_fn` returns logits and the warp
    softmaxes its token's row before the selection, in place of a separate
    softmax launch. The row must fit one step of the warp, which holds for 128
    experts.
    """

    comptime assert expert_indices.flat_rank == 2
    comptime assert expert_weights.flat_rank == 2
    comptime assert ExpertScoresLayoutType.flat_rank == 2

    comptime assert (
        ExpertScoresLayoutType.static_shape[1] == n_routed_experts
    ), "expert_scores.static_shape[1] must be equal to n_routed_experts"

    comptime assert (
        expert_weights.static_shape[1] == n_experts_per_tok
    ), "expert_weights.static_shape[1] must be equal to n_experts_per_tok"

    comptime assert (
        expert_indices.static_shape[1] == n_experts_per_tok
    ), "expert_indices.static_shape[1] must be equal to n_experts_per_tok"

    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "num_threads must be a whole number of warps"

    comptime assert (
        n_experts_per_tok <= WARP_SIZE and n_experts_per_tok <= n_routed_experts
    ), "each lane writes one selected expert"

    var token_idx = block_idx.x * (num_threads // WARP_SIZE) + Int(warp_id())
    var lane = Int(lane_id())

    # Dependents read the routing only after their own wait, so releasing
    # them at entry lets their prologue overlap this kernel.
    with PDL[overlap_at_beginning=True]():
        if token_idx < Int(num_tokens):
            var selected, weight = route_token_single_group[
                n_routed_experts,
                n_experts_per_tok,
                norm_weights,
                sigmoid_scores,
                softmax_scores,
            ](
                lane,
                token_idx,
                routed_scaling_factor,
                scores_input_fn,
                bias_input_fn,
            )
            if lane < n_experts_per_tok:
                expert_indices.store((token_idx, lane), selected)
                expert_weights[token_idx, lane] = weight
                comptime if packed:
                    var out = packed_p.unsafe_value()
                    var row = token_idx * 2 * n_experts_per_tok
                    out.unsafe_offset(row + lane)[] = selected.cast[
                        scores_type
                    ]()
                    out.unsafe_offset(row + n_experts_per_tok + lane)[] = weight


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(
    t"single_group_router_eplb_{scores_type}_{bias_type}_t{num_threads}_n{num_log}_r{max_replicas}_h{Int(hash_decorrelate)}",
)
def single_group_router_eplb_kernel[
    scores_type: DType,
    bias_type: DType,
    ExpertIndicesLayoutType: TensorLayout,  # phy ids out
    ExpertIndicesLogLayoutType: TensorLayout,  # log ids out (for histogram)
    ExpertWeightsLayoutType: TensorLayout,
    ExpertScoresLayoutType: TensorLayout,
    ExpertBiasLayoutType: TensorLayout,
    LogcntLayoutType: TensorLayout,
    Log2phyLayoutType: TensorLayout,
    LayerIdxLayoutType: TensorLayout,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    num_threads: Int,
    num_log: Int,
    max_replicas: Int,
    hash_decorrelate: Bool,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
](
    expert_indices: TileTensor[
        mut=True, .int32, ExpertIndicesLayoutType, MutAnyOrigin
    ],  # phy ids
    expert_indices_log: TileTensor[
        mut=True, .int32, ExpertIndicesLogLayoutType, MutAnyOrigin
    ],  # log ids (for EPLB histogram)
    expert_weights: TileTensor[
        mut=True, scores_type, ExpertWeightsLayoutType, MutAnyOrigin
    ],
    expert_bias: TileTensor[bias_type, ExpertBiasLayoutType, ImmAnyOrigin],
    logcnt: TileTensor[.int32, LogcntLayoutType, ImmAnyOrigin],
    log2phy: TileTensor[.int32, Log2phyLayoutType, ImmAnyOrigin],
    layer_idx: TileTensor[.int32, LayerIdxLayoutType, ImmAnyOrigin],
    routed_scaling_factor: Float32,
    scores_input_fn: ScoresInputFnType,
):
    """Single-group MoE router fused with EPLB log->phy remap.

    Selects with `_block_top_k`, then at the K writers performs the EPLB
    lookup using a per-block SMEM cache of the current layer's logcnt/log2phy
    slice. Scores are read only through `scores_input_fn`, a closure of type
    `ScoresInputFnType`.

    Backend specialization:
      - NVIDIA: cp.async issues the table fetch up front; sort hides the latency.
      - AMD/Apple: plain ld_global into registers up front, ds_write later.
    """

    comptime assert expert_indices.flat_rank == 2
    comptime assert expert_indices_log.flat_rank == 2
    comptime assert expert_weights.flat_rank == 2
    comptime assert ExpertScoresLayoutType.flat_rank == 2
    comptime assert expert_bias.flat_rank == 1
    comptime assert logcnt.flat_rank == 2
    comptime assert log2phy.flat_rank == 3
    comptime assert layer_idx.flat_rank == 1

    comptime assert (
        ExpertScoresLayoutType.static_shape[1] == n_routed_experts
    ), "expert_scores.static_shape[1] must be equal to n_routed_experts"
    comptime assert (
        expert_indices.static_shape[1] == n_experts_per_tok
    ), "expert_indices.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        expert_indices_log.static_shape[1] == n_experts_per_tok
    ), "expert_indices_log.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        num_threads == n_routed_experts
    ), "num_threads must be equal to n_routed_experts"

    # The weight reduction below is a lane_group_sum over n_experts_per_tok
    # lanes, which must be a power of two.
    comptime assert (
        n_experts_per_tok.is_power_of_two()
    ), "n_experts_per_tok must be a power of two"

    comptime assert (
        logcnt.static_shape[1] == num_log
    ), "logcnt.static_shape[1] must equal num_log"
    comptime assert (
        log2phy.static_shape[1] == num_log
    ), "log2phy.static_shape[1] must equal num_log"
    comptime assert (
        log2phy.static_shape[2] == max_replicas
    ), "log2phy.static_shape[2] must equal max_replicas"

    var token_idx = block_idx.x
    var tid = thread_idx.x
    var w_id = warp_id()
    var l_id = lane_id()
    var thread_expert_bias = expert_bias[tid].cast[scores_type]()

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        var Lidx = Int(layer_idx[Idx[0]][0])

        var thread_expert_score = scores_input_fn[width=1]((token_idx, tid))
        var biased_score = thread_expert_score + thread_expert_bias

        var sorted_val3 = _block_top_k[n_experts_per_tok, num_threads](
            biased_score
        )

        # ============================================================
        # REMAP + STORE (warp 0 only)
        # ============================================================
        if w_id == 0:
            comptime assert (
                max_replicas == 1
                or max_replicas == 2
                or max_replicas == 4
                or max_replicas == 8
                or max_replicas == 16
            ), "max_replicas must be a SIMD-loadable width (1,2,4,8,16)"

            # Hoisted out of the `if l_id < K` so non-writer lanes still
            # have valid registers for the reduction's uniform shuffles.
            var log: Int = 0
            var original_weight: Scalar[scores_type] = 0
            var cnt: Int = 1
            var phy_all = SIMD[.int32, max_replicas](0)

            if l_id < n_experts_per_tok:
                log = Int(sorted_val3.p)

                # Burst load #1 — original_weight (existing).
                original_weight = scores_input_fn[width=1]((token_idx, log))

                # Burst load #2 — full log2phy[Lidx, log, :] slice.
                # One 4*max_replicas-byte HBM transaction (16B for mr=4,
                # 32B for mr=8). Replica selection moves into registers.
                phy_all = log2phy.load[width=max_replicas]((Lidx, log, Idx[0]))

                # Burst load #3 — cnt (only when mr > 1).
                comptime if max_replicas > 1:
                    cnt = Int(logcnt[Lidx, log][0])

            # ---------- Weight reduction (loads above are in flight) ----
            var weights_sum = warp.lane_group_sum[num_lanes=n_experts_per_tok](
                original_weight
            )
            comptime if norm_weights:
                original_weight /= weights_sum
            original_weight *= Scalar[scores_type](routed_scaling_factor)

            # ---------- Replica pick + store (all register ops) ---------
            if l_id < n_experts_per_tok:
                var r = _pick_replica[
                    max_replicas, hash_decorrelate, n_experts_per_tok
                ](log, cnt, token_idx, Int(l_id))

                var phy: Int32
                comptime if max_replicas == 1:
                    phy = phy_all[0]
                else:
                    # Comptime-unrolled select chain. Keeps phy_all in
                    # registers — dynamic SIMD indexing can otherwise
                    # spill to local memory on some lowerings.
                    phy = phy_all[0]
                    comptime for ri in range(1, max_replicas):
                        if r == ri:
                            phy = phy_all[ri]

                expert_indices.store((token_idx, l_id), phy)
                expert_indices_log.store((token_idx, l_id), Int32(log))
                expert_weights[token_idx, l_id] = original_weight


@inline(.always)
def single_group_router[
    scores_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weight: TileTensor[mut=True, scores_type, ...],
    expert_scores: TileTensor[mut=False, scores_type, ...],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Launch the single-group MoE router on GPU.

    One warp per token. Selects the top n_experts_per_tok experts by
    corrected score, ties to the lower expert.

    Parameters:
        scores_type: DType of routing scores and output weights.
        bias_type: DType of the expert correction bias.
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        expert_scores: Input routing scores. Shape: [num_tokens, n_routed_experts].
        expert_bias: Per-expert correction bias used for selection only.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
    """

    def load_scores[
        width: Int
    ](coords: Coord) {var expert_scores} -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-scores lambda contract is rank 2"
        return expert_scores.load[width=width](coords)

    single_group_router[
        n_routed_experts,
        n_experts_per_tok,
        norm_weights,
    ](
        expert_indices,
        expert_weight,
        expert_scores.layout,
        load_scores,
        expert_bias,
        routed_scaling_factor,
        context,
    )


def single_group_router[
    scores_type: DType,
    bias_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    packed: Bool = False,
    sigmoid_scores: Bool = False,
    softmax_scores: Bool = False,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weight: TileTensor[mut=True, scores_type, ...],
    scores_layout: Some[TensorLayout],
    scores_input_fn: ScoresInputFnType,
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
    packed_p: Optional[MutPointer[Scalar[scores_type], MutAnyOrigin]] = None,
) raises:
    """Launch the single-group MoE router on GPU, loading scores via a lambda.

    The kernel reads scores only through `scores_input_fn`, so the scores
    tensor is described by its layout alone.

    Parameters:
        scores_type: DType of routing scores and output weights.
        bias_type: DType of the expert correction bias.
        ScoresInputFnType: Type of the closure that loads the routing
            scores (inferred).
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token, at most the warp size.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.
        packed: Also write `packed_p` (Muse Spark's decode routing).
        sigmoid_scores: If True, `scores_input_fn` returns logits and the
            kernel takes their sigmoid after issuing all of a token's loads.
        softmax_scores: `scores_input_fn` returns logits, which the kernel
            softmaxes per token.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        scores_layout: Layout of the routing scores. Shape:
            [num_tokens, n_routed_experts].
        scores_input_fn: Closure that loads the score at a
            `[token, expert]` coordinate. It runs on the device, so it
            must copy what it captures.
        expert_bias: Per-expert correction bias used for selection only.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
        packed_p: With `packed`, the `[num_tokens, 2 * n_experts_per_tok]`
            output of each token's ids, as `scores_type`, then its weights.
    """

    def load_bias[
        width: Int
    ](coords: Coord) {var expert_bias} -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-bias lambda contract is rank 2"
        return expert_bias.load[width=width]((Int(coords[1]),)).cast[
            scores_type
        ]()

    single_group_router[
        n_routed_experts,
        n_experts_per_tok,
        norm_weights,
        packed=packed,
        sigmoid_scores=sigmoid_scores,
        softmax_scores=softmax_scores,
    ](
        expert_indices,
        expert_weight,
        scores_layout,
        scores_input_fn,
        load_bias,
        routed_scaling_factor,
        context,
        packed_p,
    )


def single_group_router[
    scores_type: DType,
    bias_type: DType,
    ids_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weight: TileTensor[mut=True, scores_type, ...],
    scores_layout: Some[TensorLayout],
    scores_input_fn: ScoresInputFnType,
    expert_bias: TileTensor[mut=False, bias_type, ...],
    image_bias: TileTensor[mut=False, bias_type, ...],
    token_ids: TileTensor[mut=False, ids_type, ...],
    image_token_id: Int64,
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Launch the single-group MoE router on GPU, selecting with
    `image_bias` for tokens whose id is `image_token_id` and with
    `expert_bias` for the rest.

    Parameters:
        scores_type: DType of routing scores and output weights.
        bias_type: DType of both selection biases.
        ids_type: DType of the token ids.
        ScoresInputFnType: Type of the closure that loads the routing
            scores (inferred).
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        scores_layout: Layout of the routing scores. Shape:
            [num_tokens, n_routed_experts].
        scores_input_fn: Closure that loads the score at a
            `[token, expert]` coordinate. It runs on the device, so it
            must copy what it captures.
        expert_bias: Per-expert selection bias of the other tokens.
        image_bias: Per-expert selection bias of the image tokens.
        token_ids: Token ids. Shape: [num_tokens].
        image_token_id: The id that marks an image token.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
    """

    def load_bias[
        width: Int
    ](coords: Coord) {
        var expert_bias, var image_bias, var token_ids, var image_token_id
    } -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-bias lambda contract is rank 2"
        var expert = Int(coords[1])
        # Both biases load unconditionally, so neither load waits on the
        # token id.
        var text = expert_bias.load[width=width]((expert,))
        var image = image_bias.load[width=width]((expert,))
        var token_id = token_ids.load[width=1]((Int(coords[0]),))
        var bias = (
            image if token_id.cast[DType.int64]() == image_token_id else text
        )
        return bias.cast[scores_type]()

    single_group_router[
        n_routed_experts,
        n_experts_per_tok,
        norm_weights,
    ](
        expert_indices,
        expert_weight,
        scores_layout,
        scores_input_fn,
        load_bias,
        routed_scaling_factor,
        context,
    )


def single_group_router[
    scores_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    BiasInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    packed: Bool = False,
    sigmoid_scores: Bool = False,
    softmax_scores: Bool = False,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weight: TileTensor[mut=True, scores_type, ...],
    scores_layout: Some[TensorLayout],
    scores_input_fn: ScoresInputFnType,
    bias_input_fn: BiasInputFnType,
    routed_scaling_factor: Float32,
    context: DeviceContext,
    packed_p: Optional[MutPointer[Scalar[scores_type], MutAnyOrigin]] = None,
) raises:
    """Launch the single-group MoE router on GPU, loading scores and the
    selection bias via lambdas.

    `bias_input_fn` takes the same `[token, expert]` coordinate as the
    scores, so the selection bias may differ per token.

    Parameters:
        scores_type: DType of routing scores and output weights.
        ScoresInputFnType: Type of the closure that loads the routing
            scores (inferred).
        BiasInputFnType: Type of the closure that loads the selection
            bias (inferred).
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor. An all-zero selection keeps
            zero weights.
        packed: Also write `packed_p` (Muse Spark's decode routing).
        sigmoid_scores: If True, `scores_input_fn` returns logits and the
            kernel takes their sigmoid after issuing all of a token's loads.
        softmax_scores: `scores_input_fn` returns logits, which the kernel
            softmaxes per token.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        scores_layout: Layout of the routing scores. Shape:
            [num_tokens, n_routed_experts].
        scores_input_fn: Closure that loads the score at a
            `[token, expert]` coordinate. It runs on the device, so it
            must copy what it captures.
        bias_input_fn: Closure that loads the selection bias at a
            `[token, expert]` coordinate, in `scores_type`. It runs on the
            device, so it must copy what it captures.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
        packed_p: With `packed`, the `[num_tokens, 2 * n_experts_per_tok]`
            output of each token's ids, as `scores_type`, then its weights.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Single group router is only supported on GPU"

    var num_tokens = Int(scores_layout.shape[0]())
    if num_tokens == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.router_single_group", task_id=Int(gpu_ctx.device().id)
    ):
        # Several tokens a block keep large batches in one wave.
        comptime tokens_per_block = 4
        comptime num_threads = (
            tokens_per_block * gpu_ctx.default_device_info.warp_size
        )

        comptime kernel = single_group_router_kernel[
            scores_type,
            expert_indices.LayoutType,
            expert_weight.LayoutType,
            type_of(scores_layout),
            n_routed_experts,
            n_experts_per_tok,
            norm_weights,
            num_threads,
            ScoresInputFnType=ScoresInputFnType,
            BiasInputFnType=BiasInputFnType,
            ExpertIndicesEngine=expert_indices.Engine,
            ExpertWeightsEngine=expert_weight.Engine,
            packed=packed,
            sigmoid_scores=sigmoid_scores,
            softmax_scores=softmax_scores,
        ]

        gpu_ctx.enqueue_function[kernel](
            expert_indices,
            expert_weight,
            Int32(num_tokens),
            routed_scaling_factor,
            packed_p,
            execution_config=pdl_launch_config(
                grid_dim=ceildiv(num_tokens, tokens_per_block),
                block_dim=num_threads,
                pdl_level=PDLLevel.ON,
            ),
            host_args=(scores_input_fn, bias_input_fn),
        )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(
    t"router_gemv_partials_{hidden_type}_{weight_type}_{accum_type}_t{num_threads}"
)
def router_gemv_partials_kernel[
    hidden_type: DType,
    weight_type: DType,
    accum_type: DType,
    PartialsLayoutType: TensorLayout,
    HiddenLayoutType: TensorLayout,
    GateWeightLayoutType: TensorLayout,
    hidden_size: Int,
    num_splits: Int,
    tile_tokens: Int,
    tile_experts: Int,
    num_threads: Int,
](
    partials: TileTensor[
        mut=True, accum_type, PartialsLayoutType, MutAnyOrigin
    ],
    hidden: TileTensor[hidden_type, HiddenLayoutType, ImmAnyOrigin],
    gate_weight: TileTensor[weight_type, GateWeightLayoutType, ImmAnyOrigin],
):
    """Writes `partials[s, t, e] = hidden[t, slice s] . gate_weight[e, slice s]`.

    Splits the hidden dimension into `num_splits` slices so that a decode
    batch spreads over the whole GPU. Each block stages a
    `tile_tokens x slice` block of hidden rows and a `tile_experts x slice`
    block of gate rows in shared memory, both in `weight_type`, then each
    thread computes one (token, expert) dot product in `accum_type`.
    """
    comptime assert partials.flat_rank == 3
    comptime assert hidden.flat_rank == 2
    comptime assert gate_weight.flat_rank == 2
    comptime assert num_threads == tile_tokens * tile_experts
    comptime slice_len = hidden_size // num_splits
    comptime assert slice_len * num_splits == hidden_size
    comptime vec = 4
    comptime assert slice_len % vec == 0
    # Rows hold a whole number of vectors, so every vector read below is
    # aligned to the vector size. The extra vector of padding spreads a
    # warp's rows over distinct banks.
    comptime stride = slice_len + vec
    comptime vec_align = align_of[SIMD[weight_type, vec]]()

    var num_tokens = Int(hidden.dim(0))
    var first_expert = block_idx.x * tile_experts
    var split = block_idx.y
    var first_token = block_idx.z * tile_tokens
    var k0 = split * slice_len
    var tid = thread_idx.x

    var w_smem = unsafe_stack_allocation[
        tile_experts * stride,
        Scalar[weight_type],
        address_space=.shared,
        alignment=vec_align,
    ]()
    var x_smem = unsafe_stack_allocation[
        tile_tokens * stride,
        Scalar[weight_type],
        address_space=.shared,
        alignment=vec_align,
    ]()

    for i in range(tid * vec, tile_experts * slice_len, num_threads * vec):
        var r, k = divmod(i, slice_len)
        var w = gate_weight.load[width=vec]((first_expert + r, k0 + k))
        w_smem.unsafe_store(r * stride + k, w)

    with PDL():
        for i in range(tid * vec, tile_tokens * slice_len, num_threads * vec):
            var r, k = divmod(i, slice_len)
            var x = SIMD[weight_type, vec](0)
            if first_token + r < num_tokens:
                x = hidden.load[width=vec]((first_token + r, k0 + k)).cast[
                    weight_type
                ]()
            x_smem.unsafe_store(r * stride + k, x)
        barrier()

        var t, e = divmod(tid, tile_experts)
        var acc = SIMD[accum_type, vec](0)
        for k in range(0, slice_len, vec):
            acc += (
                x_smem.unsafe_load[width=vec, alignment=vec_align](
                    t * stride + k
                ).cast[accum_type]()
                * w_smem.unsafe_load[width=vec, alignment=vec_align](
                    e * stride + k
                ).cast[accum_type]()
            )
        if first_token + t < num_tokens:
            partials.store(
                (split, first_token + t, first_expert + e),
                acc.reduce_add(),
            )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"router_gemv_mma_{hidden_type}_{weight_type}_t{num_threads}")
def router_gemv_mma_kernel[
    hidden_type: DType,
    weight_type: DType,
    logits_type: DType,
    LogitsLayoutType: TensorLayout,
    HiddenLayoutType: TensorLayout,
    GateWeightLayoutType: TensorLayout,
    hidden_size: Int,
    num_threads: Int,
    pdl_level: PDLLevel,
](
    logits: TileTensor[mut=True, logits_type, LogitsLayoutType, MutAnyOrigin],
    hidden: TileTensor[hidden_type, HiddenLayoutType, ImmAnyOrigin],
    gate_weight: TileTensor[weight_type, GateWeightLayoutType, ImmAnyOrigin],
):
    """Writes `logits = hidden @ gate_weight.T` on tensor cores, in float32.

    A block computes one 16-token by 8-expert tile. Each warp takes one slice
    of the hidden dimension with `m16n8k16` MMAs, loading its fragments from
    global memory, and the block adds the warps' tiles in shared memory in a
    fixed order. A lane loads 8 adjacent values of a row a step and gives 4 to
    each of two MMAs; the hidden and gate fragments take the same permutation
    of the slice, so a tile still holds the slice's dot products. Products of
    two bf16 values are exact in float32, so only the rounding of the sums
    differs from a float32 GEMV. The gate fragments load before the wait on
    the kernel that writes the hidden states, so the weight read overlaps it.
    """
    comptime assert (
        hidden_type == .bfloat16
        and weight_type == .bfloat16
        and logits_type == .float32
    ), "the MMAs take bf16 operands and accumulate in float32"
    comptime assert logits.flat_rank == 2
    comptime assert hidden.flat_rank == 2
    comptime assert gate_weight.flat_rank == 2
    comptime warps = num_threads // WARP_SIZE
    comptime slice_len = hidden_size // warps
    comptime assert slice_len * warps == hidden_size
    comptime assert slice_len % 32 == 0, "a step covers 32 of a slice"
    comptime steps = slice_len // 32

    var num_tokens = Int(hidden.dim(0))
    var first_expert = block_idx.x * 8
    var first_token = block_idx.y * 16
    var warp = Int(warp_id())
    var lane = Int(lane_id())
    var g, t = divmod(lane, 4)
    var k0 = warp * slice_len + 8 * t

    comptime vec_align = align_of[SIMD[logits_type, 4]]()
    var tiles = unsafe_stack_allocation[
        num_threads * 4,
        Scalar[logits_type],
        address_space=.shared,
        alignment=vec_align,
    ]()

    var w = Array[SIMD[weight_type, 8], steps](fill=SIMD[weight_type, 8](0))
    comptime for s in range(steps):
        w[s] = gate_weight.load[width=8]((first_expert + g, k0 + 32 * s))

    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()
    var r0 = first_token + g
    var r1 = r0 + 8
    var acc_lo = SIMD[logits_type, 4](0)
    var acc_hi = SIMD[logits_type, 4](0)
    comptime for s in range(steps):
        var x0 = SIMD[hidden_type, 8](0)
        var x1 = SIMD[hidden_type, 8](0)
        if r0 < num_tokens:
            x0 = hidden.load[width=8]((r0, k0 + 32 * s))
        if r1 < num_tokens:
            x1 = hidden.load[width=8]((r1, k0 + 32 * s))
        # The A fragment holds rows g and g + 8 by column pairs.
        var a_lo = SIMD[hidden_type, 8](
            x0[0], x0[1], x1[0], x1[1], x0[2], x0[3], x1[2], x1[3]
        )
        var a_hi = SIMD[hidden_type, 8](
            x0[4], x0[5], x1[4], x1[5], x0[6], x0[7], x1[6], x1[7]
        )
        mma(acc_lo, a_lo, w[s].slice[4, offset=0](), acc_lo)
        mma(acc_hi, a_hi, w[s].slice[4, offset=4](), acc_hi)
    tiles.unsafe_store[alignment=vec_align](
        (warp * WARP_SIZE + lane) * 4, acc_lo + acc_hi
    )
    barrier()
    if warp == 0:
        var acc = tiles.unsafe_load[width=4, alignment=vec_align](lane * 4)
        comptime for v in range(1, warps):
            acc += tiles.unsafe_load[width=4, alignment=vec_align](
                (v * WARP_SIZE + lane) * 4
            )
        # The C fragment holds columns 2t and 2t + 1 of rows g and g + 8.
        var e = first_expert + 2 * t
        if r0 < num_tokens:
            logits.store((r0, e), acc.slice[2, offset=0]())
        if r1 < num_tokens:
            logits.store((r1, e), acc.slice[2, offset=2]())
    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(
    t"router_gemv_partials_warp_{hidden_type}_{weight_type}_{accum_type}_t{num_threads}"
)
def router_gemv_partials_warp_kernel[
    hidden_type: DType,
    weight_type: DType,
    accum_type: DType,
    PartialsLayoutType: TensorLayout,
    HiddenLayoutType: TensorLayout,
    GateWeightLayoutType: TensorLayout,
    n_routed_experts: Int,
    hidden_size: Int,
    num_splits: Int,
    num_threads: Int,
](
    partials: TileTensor[
        mut=True, accum_type, PartialsLayoutType, MutUnsafeUntrackedOrigin
    ],
    hidden: TileTensor[hidden_type, HiddenLayoutType, ImmUnsafeUntrackedOrigin],
    gate_weight: TileTensor[
        weight_type, GateWeightLayoutType, ImmUnsafeUntrackedOrigin
    ],
):
    """Writes the partials of `router_gemv_partials_kernel` for a few tokens.

    Each warp owns one (expert, split) pair and keeps that slice of the gate
    row in registers, so the gate weights are read once from global memory
    whatever the token count. A 16-token tile would leave most threads of
    `router_gemv_partials_kernel` idle on a decode step.
    """
    comptime assert partials.flat_rank == 3
    comptime assert hidden.flat_rank == 2
    comptime assert gate_weight.flat_rank == 2
    comptime assert num_threads % WARP_SIZE == 0
    comptime slice_len = hidden_size // num_splits
    comptime assert slice_len * num_splits == hidden_size
    comptime vec = 4
    comptime assert slice_len % vec == 0
    comptime steps = ceildiv(slice_len, WARP_SIZE * vec)

    var pair = block_idx.x * (num_threads // WARP_SIZE) + warp_id()
    if pair >= n_routed_experts * num_splits:
        return
    var expert, split = divmod(pair, num_splits)
    var k0 = split * slice_len
    var lane = lane_id()

    var w = Array[SIMD[weight_type, vec], steps](fill=SIMD[weight_type, vec](0))
    comptime for i in range(steps):
        var k = (i * WARP_SIZE + lane) * vec
        if k < slice_len:
            w[i] = gate_weight.load[width=vec]((expert, k0 + k))

    with PDL():
        for t in range(Int(hidden.dim(0))):
            var acc = SIMD[accum_type, vec](0)
            comptime for i in range(steps):
                var k = (i * WARP_SIZE + lane) * vec
                if k < slice_len:
                    acc += (
                        hidden.load[width=vec]((t, k0 + k))
                        .cast[weight_type]()
                        .cast[accum_type]()
                        * w[i].cast[accum_type]()
                    )
            var total = warp.sum(acc)
            if lane == 0:
                partials.store((split, t, expert), total)


@inline(.always)
def _single_group_router_on_partials[
    scores_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    num_splits: Int,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    partials: TileTensor[mut=False, scores_type, ...],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Runs the single-group router on the sigmoid of summed partial scores.

    `partials` stacks `num_splits` blocks of `[num_tokens, n_routed_experts]`
    partial dot products along its first axis. The loader adds the blocks,
    so no separate reduction runs.
    """
    var num_tokens = Int(partials.dim(0)) // num_splits
    # ptxas holds each later load behind a sigmoid's division in the loader,
    # so on NVIDIA the kernel takes the sigmoid after its loads. Other
    # targets keep the loader's sigmoid and their codegen.
    comptime sigmoid_scores = context.target.is_nvidia_gpu()

    def load_scores[
        width: Int
    ](coords: Coord) {var partials} -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-scores lambda contract is rank 2"
        var score = partials.load[width=width](coords)
        var tokens = Int(partials.dim(0)) // num_splits
        comptime for split in range(1, num_splits):
            score += partials.load[width=width](
                (split * tokens + Int(coords[0]), Int(coords[1]))
            )
        comptime if sigmoid_scores:
            return score
        return sigmoid(score)

    single_group_router[
        n_routed_experts,
        n_experts_per_tok,
        norm_weights,
        sigmoid_scores=sigmoid_scores,
    ](
        expert_indices,
        expert_weights,
        row_major((num_tokens, Idx[n_routed_experts])),
        load_scores,
        expert_bias,
        routed_scaling_factor,
        context,
    )


# Rows up to which `sigmoid_gemv_single_group_router` computes a bf16 gate's
# logits with `router_gemv_mma_kernel`; above it, `matmul` does. The value is
# the SM100 row window of the `moe.router.gate.mixed.gemv` op, so above it the
# fused op takes the same matmul dispatch as that op. It is not a measured
# crossover of the tensor-core kernel.
comptime _MMA_ROUTER_GEMV_MAX_TOKENS = 128


@inline(.always)
def sigmoid_gemv_single_group_router[
    hidden_type: DType,
    weight_type: DType,
    scores_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    hidden: TileTensor[mut=False, hidden_type, address_space=.generic, ...],
    gate_weight: TileTensor[
        mut=False, weight_type, address_space=.generic, ...
    ],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Runs the sigmoid single-group MoE router, computing its gate GEMV.

    Equivalent to `single_group_router` on
    `sigmoid(hidden.cast[weight_type]() @ gate_weight.T)`, with the products
    and their sums in `scores_type`. The GEMV splits the hidden dimension
    across blocks and writes partial dot products; the router kernel adds
    them as it loads its scores and applies the sigmoid, so no separate
    reduction runs. On SM80 and newer NVIDIA GPUs, with bf16 hidden states
    and gate, float32 scores, `n_routed_experts` a multiple of 8 and
    `hidden_size` a multiple of 512, `router_gemv_mma_kernel` instead
    writes the logits on tensor cores (above `_MMA_ROUTER_GEMV_MAX_TOKENS`
    rows, the matmul dispatch does).

    Parameters:
        hidden_type: DType of the hidden states.
        weight_type: DType of the gate weight.
        scores_type: DType the GEMV accumulates in, and of the scores and
            output weights: `weight_type` or float32.
        bias_type: DType of the expert correction bias.
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        hidden: Hidden states. Shape: [num_tokens, hidden_size].
        gate_weight: Router weight. Shape: [n_routed_experts, hidden_size].
        expert_bias: Per-expert correction bias used for selection only.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Sigmoid GEMV single group router is only supported on GPU"
    # TODO(GEX-3342): the warp bitonic top-k is wrong on Metal.
    comptime assert (
        not context.target.is_apple_gpu()
    ), "Sigmoid GEMV single group router is not supported on Apple GPUs"
    comptime assert (
        scores_type == weight_type or scores_type == .float32
    ), "the gate GEMV accumulates in the weight's dtype or in float32"
    comptime assert gate_weight.static_shape[0] == n_routed_experts
    comptime hidden_size = gate_weight.static_shape[1]

    var num_tokens = Int(hidden.dim(0))
    if num_tokens == 0:
        return

    # A bf16 gate accumulating in float32 runs its GEMV on tensor cores, where
    # one block reads a tile's weight rows once; the CUDA-core split-K GEMV is
    # slower on B200 at a `[288, 4096]` gate.
    comptime mma_threads = 512
    comptime use_mma = (
        context.target._is_sm_8x_or_newer()
        and hidden_type == .bfloat16
        and weight_type == .bfloat16
        and scores_type == .float32
        and n_routed_experts % 8 == 0
        and hidden_size % (mma_threads // WARP_SIZE * 32) == 0
    )
    # The tensor-core GEMV writes whole logits. The split-K GEMV writes a
    # block of partial dot products a split, which the router adds.
    comptime num_splits = 1 if use_mma else _router_gemv_num_splits[hidden_size]
    var partials = context.enqueue_create_buffer[scores_type](
        num_splits * num_tokens * n_routed_experts
    )
    var scores = TileTensor(
        partials, row_major((num_splits * num_tokens, Idx[n_routed_experts]))
    )

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.sigmoid_gemv_router_single_group",
        task_id=Int(context.device().id),
    ):
        comptime if use_mma:
            # Each 16 rows read the weight again, so a large batch takes the
            # matmul dispatch.
            if num_tokens > _MMA_ROUTER_GEMV_MAX_TOKENS:
                matmul[transpose_b=True](scores, hidden, gate_weight, context)
            else:
                comptime gemv = router_gemv_mma_kernel[
                    hidden_type,
                    weight_type,
                    scores_type,
                    scores.LayoutType,
                    hidden.LayoutType,
                    gate_weight.LayoutType,
                    hidden_size,
                    mma_threads,
                    PDLLevel.ON,
                ]
                context.enqueue_function[gemv](
                    scores,
                    hidden,
                    gate_weight,
                    execution_config=pdl_launch_config(
                        grid_dim=(
                            n_routed_experts // 8,
                            ceildiv(num_tokens, 16),
                        ),
                        block_dim=mma_threads,
                        pdl_level=PDLLevel.ON,
                    ),
                )
        else:
            _enqueue_router_gemv_partials[n_routed_experts, num_splits](
                partials, hidden, gate_weight, context
            )
        _single_group_router_on_partials[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
            num_splits=num_splits,
        ](
            expert_indices,
            expert_weights,
            scores.as_imm(),
            expert_bias,
            routed_scaling_factor,
            context,
        )
    _ = partials^


def sigmoid_gemv_group_limited_router[
    hidden_type: DType,
    weight_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_groups: Int,
    topk_group: Int,
    norm_weights: Bool,
    packed: Bool = False,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, weight_type, ...],
    hidden: TileTensor[mut=False, hidden_type, ...],
    gate_weight: TileTensor[mut=False, weight_type, ...],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
    packed_p: Optional[
        MutPointer[Scalar[weight_type], MutUnsafeUntrackedOrigin]
    ] = None,
) raises:
    """Runs the sigmoid group-limited MoE router, computing its gate GEMV.

    Equivalent to `router_group_limited` on
    `sigmoid(hidden.cast[weight_type]() @ gate_weight.T)`. The GEMV writes
    partial dot products over hidden-dimension splits; the router adds them
    and applies the sigmoid as it loads its scores, so no separate reduction
    or sigmoid runs.

    Parameters:
        hidden_type: DType of the hidden states.
        weight_type: DType of the gate weight, the scores and output weights.
        bias_type: DType of the expert correction bias.
        n_routed_experts: Total number of experts.
        n_experts_per_tok: Experts selected per token.
        n_groups: Number of expert groups.
        topk_group: Groups kept per token.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.
        packed: Also write `packed_p`.

    Inputs:
        expert_indices: Output expert indices. Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights. Shape: [num_tokens, n_experts_per_tok].
        hidden: Hidden states. Shape: [num_tokens, hidden_size].
        gate_weight: Router weight. Shape: [n_routed_experts, hidden_size].
        expert_bias: Per-expert correction bias used for selection only.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
        packed_p: With `packed`, the `[num_tokens, 2 * n_experts_per_tok]`
            output of each token's ids, as `weight_type`, then its weights.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Sigmoid GEMV group-limited router is only supported on GPU"
    # TODO(GEX-3342): the warp bitonic top-k is wrong on Metal.
    comptime assert (
        not context.target.is_apple_gpu()
    ), "Sigmoid GEMV group-limited router is not supported on Apple GPUs"
    comptime assert gate_weight.static_shape[0] == n_routed_experts
    comptime num_splits = _router_gemv_num_splits[gate_weight.static_shape[1]]

    var num_tokens = Int(hidden.dim(0))
    if num_tokens == 0:
        return

    var partials = context.enqueue_create_buffer[weight_type](
        num_splits * num_tokens * n_routed_experts
    )
    var scores = TileTensor(
        partials,
        row_major((num_splits * num_tokens, Idx[n_routed_experts])),
    ).as_imm()

    def load_scores[
        width: Int
    ](coords: Coord) {var scores} -> SIMD[weight_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-scores lambda contract is rank 2"
        var tokens = Int(scores.dim(0)) // num_splits
        var score = scores.load[width=width](coords)
        comptime for split in range(1, num_splits):
            score += scores.load[width=width](
                (split * tokens + Int(coords[0]), Int(coords[1]))
            )
        return sigmoid(score)

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.sigmoid_gemv_router_group_limited",
        task_id=Int(context.device().id),
    ):
        _enqueue_router_gemv_partials[n_routed_experts, num_splits](
            partials, hidden, gate_weight, context
        )
        router_group_limited[
            n_routed_experts,
            n_experts_per_tok,
            n_groups,
            topk_group,
            norm_weights,
            packed=packed,
        ](
            expert_indices,
            expert_weights,
            row_major((num_tokens, Idx[n_routed_experts])),
            load_scores,
            expert_bias,
            routed_scaling_factor,
            context,
            packed_p,
        )
    _ = partials^


comptime _ROUTER_GEMV_WARP_MAX_TOKENS = 16
"""The most tokens the router GEMV runs with one warp per (expert, split)
pair; larger batches use shared-memory tiles."""


comptime _router_gemv_num_splits[
    hidden_size: Int
] = 16 if hidden_size % 64 == 0 else (
    8 if hidden_size % 32
    == 0 else (
        4 if hidden_size % 16 == 0 else (2 if hidden_size % 8 == 0 else 1)
    )
)
"""The most hidden-dimension splits of the router GEMV, up to 16, that leave
every slice a whole number of 4-wide vectors."""


def _enqueue_router_gemv_partials[
    hidden_type: DType,
    weight_type: DType,
    accum_type: DType,
    //,
    n_routed_experts: Int,
    num_splits: Int,
](
    partials: DeviceBuffer[accum_type],
    hidden: TileTensor[mut=False, hidden_type, ...],
    gate_weight: TileTensor[mut=False, weight_type, ...],
    context: DeviceContext,
) raises:
    """Writes `num_splits` stacked `[num_tokens, n_routed_experts]` blocks of
    partial gate dot products, one per hidden-dimension split, to `partials`.

    The products and their sums are in the dtype of `partials`: the weight's
    dtype or float32.
    """
    comptime hidden_size = gate_weight.static_shape[1]
    comptime tile_tokens = 16
    comptime tile_experts = 16
    comptime assert n_routed_experts % tile_experts == 0
    # The GEMV stages one slice of hidden and gate rows in shared memory; keep
    # it within the 48 KiB every target allows without opting in.
    comptime assert (tile_tokens + tile_experts) * (
        hidden_size // num_splits + 4
    ) * size_of[
        weight_type
    ]() <= 48 * 1024, "hidden_size slice does not fit in shared memory"
    comptime gemv_threads = tile_tokens * tile_experts

    var num_tokens = Int(hidden.dim(0))
    var partials_by_split = TileTensor(
        partials,
        row_major((Idx[num_splits], num_tokens, Idx[n_routed_experts])),
    )
    if num_tokens <= _ROUTER_GEMV_WARP_MAX_TOKENS:
        comptime warp_threads = 256
        comptime warps = warp_threads // WARP_SIZE
        comptime gemv_warp = router_gemv_partials_warp_kernel[
            hidden_type,
            weight_type,
            accum_type,
            partials_by_split.LayoutType,
            hidden.LayoutType,
            gate_weight.LayoutType,
            n_routed_experts,
            hidden_size,
            num_splits,
            warp_threads,
        ]
        context.enqueue_function[gemv_warp](
            partials_by_split,
            hidden,
            gate_weight,
            execution_config=pdl_launch_config(
                grid_dim=ceildiv(n_routed_experts * num_splits, warps),
                block_dim=warp_threads,
                pdl_level=PDLLevel.ON,
            ),
        )
        return
    comptime gemv = router_gemv_partials_kernel[
        hidden_type,
        weight_type,
        accum_type,
        partials_by_split.LayoutType,
        hidden.LayoutType,
        gate_weight.LayoutType,
        hidden_size,
        num_splits,
        tile_tokens,
        tile_experts,
        gemv_threads,
    ]
    context.enqueue_function[gemv](
        partials_by_split,
        hidden,
        gate_weight,
        execution_config=pdl_launch_config(
            grid_dim=(
                n_routed_experts // tile_experts,
                num_splits,
                ceildiv(num_tokens, tile_tokens),
            ),
            block_dim=gemv_threads,
            pdl_level=PDLLevel.ON,
        ),
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"sink_gate_router_{dtype}_{bias_type}_t{num_threads}")
def sink_gate_router_kernel[
    dtype: DType,
    bias_type: DType,
    ExpertIndicesLayoutType: TensorLayout,
    ExpertWeightsLayoutType: TensorLayout,
    SinkWeightsLayoutType: TensorLayout,
    LogitsLayoutType: TensorLayout,
    ExpertBiasLayoutType: TensorLayout,
    GlobalScaleLayoutType: TensorLayout,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_shared_experts: Int,
    num_threads: Int,
](
    expert_indices: TileTensor[
        mut=True, .int32, ExpertIndicesLayoutType, MutAnyOrigin
    ],
    expert_weights: TileTensor[
        mut=True, dtype, ExpertWeightsLayoutType, MutAnyOrigin
    ],
    sink_weights: TileTensor[
        mut=True, dtype, SinkWeightsLayoutType, MutAnyOrigin
    ],
    logits: TileTensor[dtype, LogitsLayoutType, ImmAnyOrigin],
    expert_bias: TileTensor[bias_type, ExpertBiasLayoutType, ImmAnyOrigin],
    global_scale: TileTensor[.float32, GlobalScaleLayoutType, ImmAnyOrigin],
    route_scale: Float32,
):
    """Fused sigmoid-gate MoE router with always-on sink (shared-expert) lanes.

    Sink lanes are gated shared experts, not attention sinks.

    One block per token, one thread per routed expert. Fuses: sigmoid(logit) +
    bias -> top-k selection (`_block_top_k`) -> softmax over the log-sigmoid of
    the selected experts' raw (unbiased) logits concatenated with
    `n_shared_experts` always-selected sink logits -> scale by
    `route_scale * global_scale`.

    Softmax over log-sigmoids equals `sigmoid(z_i) / sum_j sigmoid(z_j)`,
    computed in log space so it stays finite where the sigmoids themselves
    would underflow.

    Expert bucketing stays in `moe_create_indices`: it needs every token's
    assignment before it can build the per-expert CSR, which this
    per-token-block kernel cannot provide without a grid-wide sync.

    Parameters:
        dtype: DType of the logits input and the output weights. The score
            math itself runs in float32, the only precision the joint
            softmax has been validated at, so a low-precision dtype costs
            only the output rounding.
        bias_type: DType of the per-routed-expert selection bias.
        ExpertIndicesLayoutType: `TensorLayout` of the `expert_indices`
            output tensor.
        ExpertWeightsLayoutType: `TensorLayout` of the `expert_weights`
            output tensor.
        SinkWeightsLayoutType: `TensorLayout` of the `sink_weights` output
            tensor.
        LogitsLayoutType: `TensorLayout` of the `logits` input tensor.
        ExpertBiasLayoutType: `TensorLayout` of the `expert_bias` input
            tensor.
        GlobalScaleLayoutType: `TensorLayout` of the `global_scale` input
            tensor.
        n_routed_experts: Total number of routed experts scored per token.
            Also equals the thread count per block.
        n_experts_per_tok: Number of routed experts selected per token.
        n_shared_experts: Number of always-selected sink experts. Together
            with n_experts_per_tok, must sum to a power of two no greater
            than the warp size (the two are jointly softmax-normalized by a
            single warp-level reduction).
        num_threads: Threads per block; must equal n_routed_experts.

    Args:
        expert_indices: Output selected routed-expert index per token. Shape
            [num_tokens, n_experts_per_tok].
        expert_weights: Output routing weight per selected routed expert.
            Shape [num_tokens, n_experts_per_tok].
        sink_weights: Output routing weight per sink expert. Shape
            [num_tokens, n_shared_experts].
        logits: Input raw (pre-sigmoid) gate logits, routed experts followed
            by sink experts. Shape [num_tokens, at least n_routed_experts +
            n_shared_experts]; a wider row's tail is not read.
        expert_bias: Per-routed-expert bias added during selection only.
            Shape [n_routed_experts].
        global_scale: Single float32 scalar multiplied into every weight.
            Shape [1].
        route_scale: Compile-time-known-per-model scalar multiplied into
            every weight alongside global_scale.
    """
    comptime assert dtype.is_floating_point(), "dtype must be floating point"
    comptime assert expert_indices.flat_rank == 2
    comptime assert expert_weights.flat_rank == 2
    comptime assert sink_weights.flat_rank == 2
    comptime assert logits.flat_rank == 2
    comptime assert expert_bias.flat_rank == 1
    comptime assert global_scale.flat_rank == 1

    comptime assert (
        logits.static_shape[1] >= n_routed_experts + n_shared_experts
    ), (
        "logits.static_shape[1] must be at least n_routed_experts +"
        " n_shared_experts"
    )
    comptime assert (
        expert_weights.static_shape[1] == n_experts_per_tok
    ), "expert_weights.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        expert_indices.static_shape[1] == n_experts_per_tok
    ), "expert_indices.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        sink_weights.static_shape[1] == n_shared_experts
    ), "sink_weights.static_shape[1] must be equal to n_shared_experts"
    comptime assert (
        expert_bias.static_shape[0] == n_routed_experts
    ), "expert_bias.static_shape[0] must be equal to n_routed_experts"

    comptime assert (
        num_threads == n_routed_experts
    ), "num_threads must be equal to n_routed_experts"

    comptime k_total = n_experts_per_tok + n_shared_experts
    comptime assert k_total.is_power_of_two(), (
        "n_experts_per_tok + n_shared_experts must be a power of two (the joint"
        " softmax is one warp-level reduction)"
    )
    comptime assert (
        k_total <= WARP_SIZE
    ), "n_experts_per_tok + n_shared_experts must fit in one warp"

    var token_idx = block_idx.x
    var tid = thread_idx.x
    var warp_id = warp_id()
    var lane_id = lane_id()
    var thread_bias = Float32(expert_bias[tid])

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        var thread_logit = Float32(logits[token_idx, tid])
        var biased_score = sigmoid(thread_logit) + thread_bias

        var sorted_val3 = _block_top_k[n_experts_per_tok, num_threads](
            biased_score
        )

        # WARP 0 ONLY: compute the log-sigmoid softmax weights over the
        # selected experts plus the n_shared_experts always-on sink lanes.
        if warp_id == 0:
            # sorted_val3.u is the biased selection score; the softmax needs
            # the raw logit, so winner lanes reload it by the winning index
            # and sink lanes read their fixed columns. Lanes >= k_total sit
            # outside this reduction's warp segment and never get read.
            var raw_val: Float32 = 0
            if lane_id < n_experts_per_tok:
                raw_val = Float32(logits[token_idx, sorted_val3.p])
            elif lane_id < k_total:
                var sink_idx = n_routed_experts + (
                    Int(lane_id) - n_experts_per_tok
                )
                raw_val = Float32(logits[token_idx, sink_idx])

            # log_sigmoid(x) = min(x, 0) - log1p(exp(-abs(x))), stable where
            # sigmoid(x) itself would underflow.
            var log_score = min(raw_val, 0) - log1p(exp(-abs(raw_val)))

            var shift = warp.lane_group_max[num_lanes=k_total](log_score)
            var score = exp(log_score - shift)
            var sum_score = warp.lane_group_sum[num_lanes=k_total](score)

            var factor = route_scale * global_scale[0] / sum_score
            var weight = (score * factor).cast[dtype]()

            if lane_id < n_experts_per_tok:
                expert_indices.store((token_idx, lane_id), Int32(sorted_val3.p))
                expert_weights[token_idx, lane_id] = weight
            elif lane_id < k_total:
                sink_weights[
                    token_idx, Int(lane_id) - n_experts_per_tok
                ] = weight


@inline(.always)
def sink_gate_router[
    dtype: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    n_shared_experts: Int,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, dtype, ...],
    sink_weights: TileTensor[mut=True, dtype, ...],
    logits: TileTensor[mut=False, dtype, ...],
    expert_bias: TileTensor[mut=False, bias_type, ...],
    global_scale: TileTensor[mut=False, .float32, ...],
    route_scale: Float32,
    context: DeviceContext,
) raises:
    """Launch the fused sink-gate MoE router on GPU.

    See `sink_gate_router_kernel` for the fused computation. One block per
    token, one thread per routed expert.

    Parameters:
        dtype: DType of the logits input and the output weights.
        bias_type: DType of the expert selection bias.
        n_routed_experts: Total number of routed experts (e.g. 256 for
            Inkling-Small).
        n_experts_per_tok: Routed experts selected per token (e.g. 6 for
            Inkling-Small).
        n_shared_experts: Always-selected sink experts (e.g. 2 for
            Inkling-Small).

    Inputs:
        expert_indices: Output selected expert indices. Shape:
            [num_tokens, n_experts_per_tok].
        expert_weights: Output selected-expert weights. Shape:
            [num_tokens, n_experts_per_tok].
        sink_weights: Output sink-expert weights. Shape:
            [num_tokens, n_shared_experts].
        logits: Input raw gate logits (routed then sink columns). Shape:
            [num_tokens, at least n_routed_experts + n_shared_experts]; a
            wider row's tail is not read.
        expert_bias: Per-routed-expert selection bias.
        global_scale: Scalar float32 output-scaling weight.
        route_scale: Scalar output-scaling factor.
        context: The device context.
    """
    comptime assert (
        context.target.is_gpu()
    ), "sink_gate_router is only supported on GPU"

    if logits.dim(0) == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.router_sink_gate", task_id=Int(gpu_ctx.device().id)
    ):
        comptime num_threads = n_routed_experts

        comptime kernel = sink_gate_router_kernel[
            dtype,
            bias_type,
            expert_indices.LayoutType,
            expert_weights.LayoutType,
            sink_weights.LayoutType,
            logits.LayoutType,
            expert_bias.LayoutType,
            global_scale.LayoutType,
            n_routed_experts,
            n_experts_per_tok,
            n_shared_experts,
            num_threads,
        ]

        gpu_ctx.enqueue_function[kernel](
            expert_indices,
            expert_weights,
            sink_weights,
            logits,
            expert_bias,
            global_scale,
            route_scale,
            execution_config=pdl_launch_config(
                grid_dim=logits.dim(0),
                block_dim=num_threads,
                pdl_level=PDLLevel.ON,
            ),
        )


@inline(.always)
def _topk_router_score[
    scoring: StaticString
](logit: Float32, shift: Float32, denom: Float32) -> Float32:
    """Returns the routing score of one expert's logit.

    Parameters:
        scoring: `"softmax"` or `"sigmoid"`.

    Args:
        logit: The expert's logit.
        shift: The row's largest logit. Only softmax reads it.
        denom: The row's sum of `exp(logit - shift)`. Only softmax reads it.

    Returns:
        The expert's score.
    """
    comptime if scoring == "softmax":
        return exp(logit - shift) / denom
    return sigmoid(logit)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"topk_router_{dtype}_{scoring}_t{num_threads}")
def topk_router_kernel[
    dtype: DType,
    bias_type: DType,
    scale_type: DType,
    ExpertIndicesLayoutType: TensorLayout,
    ExpertWeightsLayoutType: TensorLayout,
    LogitsLayoutType: TensorLayout,
    ExpertBiasLayoutType: TensorLayout,
    ExpertScaleLayoutType: TensorLayout,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    scoring: StaticString,
    norm_weights: Bool,
    num_threads: Int,
](
    expert_indices: MutTileTensor[
        .int32, ExpertIndicesLayoutType, MutUnsafeUntrackedOrigin
    ],
    expert_weights: MutTileTensor[
        dtype, ExpertWeightsLayoutType, MutUnsafeUntrackedOrigin
    ],
    logits: ImmTileTensor[dtype, LogitsLayoutType, ImmUnsafeUntrackedOrigin],
    expert_bias: ImmTileTensor[
        bias_type, ExpertBiasLayoutType, ImmUnsafeUntrackedOrigin
    ],
    expert_scale: ImmTileTensor[
        scale_type, ExpertScaleLayoutType, ImmUnsafeUntrackedOrigin
    ],
    routed_scaling_factor: Float32,
):
    """Top-k MoE router over a softmax or sigmoid score. One block per token.

    Fuses: score = softmax or sigmoid of the logits -> top-k by
    `score + expert_bias` -> weight = the selected unbiased scores ->
    optional normalize -> multiply by `expert_scale` of each selected expert
    and by `routed_scaling_factor`. Every step runs in float32, so a
    half-precision model routes as a float32 one does and pays only the
    rounding of the stored weights.

    Each thread scores one expert. Threads past `n_routed_experts` pad the
    block to whole warps and never win a slot. Ties break by lower expert,
    per `_block_top_k`.

    Parameters:
        dtype: DType of the logits and the output weights.
        bias_type: DType of the selection bias.
        scale_type: DType of the per-expert weight scale.
        ExpertIndicesLayoutType: `TensorLayout` of `expert_indices`.
        ExpertWeightsLayoutType: `TensorLayout` of `expert_weights`.
        LogitsLayoutType: `TensorLayout` of `logits`.
        ExpertBiasLayoutType: `TensorLayout` of `expert_bias`.
        ExpertScaleLayoutType: `TensorLayout` of `expert_scale`.
        n_routed_experts: Number of experts scored per token.
        n_experts_per_tok: Number of experts selected per token.
        scoring: `"softmax"` over the token's experts, or `"sigmoid"` of each
            logit.
        norm_weights: If True, divide the selected weights by their sum before
            the scales.
        num_threads: Threads per block: `n_routed_experts` rounded up to a
            whole number of warps.

    Args:
        expert_indices: Output selected experts, highest score first. Shape
            [num_tokens, n_experts_per_tok].
        expert_weights: Output weight of each selected expert. Shape
            [num_tokens, n_experts_per_tok].
        logits: Input gate logits. Shape [num_tokens, n_routed_experts].
        expert_bias: Per-expert bias added to the score for the selection
            only. Shape [n_routed_experts].
        expert_scale: Per-expert scale multiplied into the weight of a
            selected expert. Shape [n_routed_experts].
        routed_scaling_factor: Scalar multiplied into every weight.
    """
    comptime assert dtype.is_floating_point(), "dtype must be floating point"
    comptime assert (
        scoring == "softmax" or scoring == "sigmoid"
    ), "scoring must be softmax or sigmoid"
    comptime assert expert_indices.flat_rank == 2
    comptime assert expert_weights.flat_rank == 2
    comptime assert logits.flat_rank == 2
    comptime assert expert_bias.flat_rank == 1
    comptime assert expert_scale.flat_rank == 1
    comptime assert (
        logits.static_shape[1] == n_routed_experts
    ), "logits.static_shape[1] must be equal to n_routed_experts"
    comptime assert (
        expert_indices.static_shape[1] == n_experts_per_tok
    ), "expert_indices.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        expert_weights.static_shape[1] == n_experts_per_tok
    ), "expert_weights.static_shape[1] must be equal to n_experts_per_tok"
    comptime assert (
        expert_bias.static_shape[0] == n_routed_experts
    ), "expert_bias.static_shape[0] must be equal to n_routed_experts"
    comptime assert (
        expert_scale.static_shape[0] == n_routed_experts
    ), "expert_scale.static_shape[0] must be equal to n_routed_experts"
    comptime assert (
        0 < n_experts_per_tok <= n_routed_experts
    ), "n_experts_per_tok must be in [1, n_routed_experts]"
    # Warp 0 holds the winners, one a lane.
    comptime assert (
        n_experts_per_tok <= WARP_SIZE
    ), "n_experts_per_tok must fit in one warp"
    comptime assert num_threads == align_up(
        n_routed_experts, WARP_SIZE
    ), "num_threads must be n_routed_experts rounded up to whole warps"

    var token_idx = block_idx.x
    var tid = thread_idx.x
    var is_expert = tid < n_routed_experts
    # The bias is a weight no earlier kernel writes, so its load can overlap
    # the predecessor grid.
    var bias: Float32 = 0
    if is_expert:
        bias = Float32(expert_bias[tid])

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        var logit = min_or_neg_inf[.float32]()
        if is_expert:
            logit = Float32(logits[token_idx, tid])

        var shift: Float32 = 0
        var denom: Float32 = 1
        comptime if scoring == "softmax":
            shift = block.max[block_size=num_threads](logit)
            denom = block.sum[block_size=num_threads](exp(logit - shift))

        var selection = min_or_neg_inf[.float32]()
        if is_expert:
            selection = _topk_router_score[scoring](logit, shift, denom) + bias

        var winners = _block_top_k[n_experts_per_tok, num_threads](selection)

        if warp_id() == 0:
            # The selection score carries the bias, so the weight is
            # rescored from the winner's logit.
            var lane = lane_id()
            var expert = winners.p
            var weight: Float32 = 0
            if lane < n_experts_per_tok:
                weight = _topk_router_score[scoring](
                    Float32(logits[token_idx, expert]), shift, denom
                )
            comptime if norm_weights:
                # Lanes past the winners hold 0, so the warp sum is the sum
                # over the winners. An all-zero selection keeps zero weights
                # rather than 0 / 0.
                var weights_sum = warp.sum(weight)
                if weights_sum != 0:
                    weight /= weights_sum
            if lane < n_experts_per_tok:
                weight *= Float32(expert_scale[expert]) * routed_scaling_factor
                expert_indices.store((token_idx, lane), Int32(expert))
                expert_weights[token_idx, lane] = weight.cast[dtype]()


@inline(.always)
def topk_router[
    dtype: DType,
    bias_type: DType,
    scale_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    scoring: StaticString,
    norm_weights: Bool,
](
    expert_indices: MutTileTensor[.int32, ...],
    expert_weights: MutTileTensor[dtype, ...],
    logits: ImmTileTensor[dtype, ...],
    expert_bias: ImmTileTensor[bias_type, ...],
    expert_scale: ImmTileTensor[scale_type, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Launch the top-k MoE router on GPU.

    See `topk_router_kernel` for the computation. One block per token, one
    thread per expert.

    Parameters:
        dtype: DType of the logits and the output weights.
        bias_type: DType of the selection bias.
        scale_type: DType of the per-expert weight scale.
        n_routed_experts: Number of experts scored per token, one thread
            each, so at most 1024.
        n_experts_per_tok: Number of experts selected per token. The
            block's top-k needs `ceil(ceil(E / W) * k / W) * k <= W` for
            `E` experts, top `k` and warp size `W`: on 32-lane warps, 512
            experts allow at most a top 8 and 1024 a top 5.
        scoring: `"softmax"` or `"sigmoid"`.
        norm_weights: If True, normalize the selected weights to sum to 1
            before the scales.

    Inputs:
        expert_indices: Output selected experts. Shape:
            [num_tokens, n_experts_per_tok].
        expert_weights: Output selected-expert weights. Shape:
            [num_tokens, n_experts_per_tok].
        logits: Input gate logits. Shape: [num_tokens, n_routed_experts].
        expert_bias: Per-expert selection bias. Shape: [n_routed_experts].
        expert_scale: Per-expert weight scale. Shape: [n_routed_experts].
        routed_scaling_factor: Scalar multiplied into every weight.
        context: The device context.
    """
    comptime assert (
        context.target.is_gpu()
    ), "topk_router is only supported on GPU"
    # TODO(GEX-3342): the warp bitonic top-k is wrong on Metal.
    comptime assert (
        not context.target.is_apple_gpu()
    ), "topk_router is not supported on Apple GPUs"

    if logits.dim(0) == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "mo.moe.router_topk", task_id=Int(gpu_ctx.device().id)
    ):
        comptime num_threads = align_up(
            n_routed_experts, gpu_ctx.default_device_info.warp_size
        )
        comptime assert (
            num_threads <= 1024
        ), "n_routed_experts must fit in one block (<= 1024 threads)"
        # `_block_top_k` keeps `n_experts_per_tok` per warp, then per warp of
        # those survivors, and its last round sorts what remains in one warp.
        comptime warp_size = gpu_ctx.default_device_info.warp_size
        comptime survivors = ceildiv(
            ceildiv(num_threads, warp_size) * n_experts_per_tok, warp_size
        ) * n_experts_per_tok
        comptime assert survivors <= warp_size, (
            "n_experts_per_tok is too large for this many experts on this"
            " warp size: E experts, top k and warp size W need"
            " ceil(ceil(E / W) * k / W) * k <= W. On 32-lane warps, 512"
            " experts allow at most a top 8 and 1024 a top 5."
        )

        comptime kernel = topk_router_kernel[
            dtype,
            bias_type,
            scale_type,
            expert_indices.LayoutType,
            expert_weights.LayoutType,
            logits.LayoutType,
            expert_bias.LayoutType,
            expert_scale.LayoutType,
            n_routed_experts,
            n_experts_per_tok,
            scoring,
            norm_weights,
            num_threads,
        ]

        gpu_ctx.enqueue_function[kernel](
            expert_indices,
            expert_weights,
            logits,
            expert_bias,
            expert_scale,
            routed_scaling_factor,
            execution_config=pdl_launch_config(
                grid_dim=logits.dim(0),
                block_dim=num_threads,
                pdl_level=PDLLevel.ON,
            ),
        )


# EPLB remap (log2hy id) kernel
@inline(.always)
def single_group_router_eplb[
    scores_type: DType,
    bias_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    num_log: Int,
    max_replicas: Int,
    hash_decorrelate: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_indices_log: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    expert_scores: TileTensor[scores_type, ...],
    expert_bias: TileTensor[bias_type, ...],
    logcnt: TileTensor[.int32, ...],
    log2phy: TileTensor[.int32, ...],
    layer_idx: TileTensor[.int32, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Launches the single-group MoE router with EPLB log->phy remap on GPU.

    Selects the top n_experts_per_tok experts per token using warp-bitonic sort
    (2 or 3 phases depending on warp size), then remaps each selected logical
    expert ID to a physical expert ID via the per-layer logcnt and log2phy
    tables. One block is launched per token.

    Parameters:
        scores_type: DType of the routing scores and output weights.
        bias_type: DType of the expert correction bias.
        n_routed_experts: Total number of routed experts.
        n_experts_per_tok: Experts selected per token, must be a power of two.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.
        num_log: Number of logical experts per layer.
        max_replicas: Maximum number of physical replicas per logical expert.
        hash_decorrelate: If True, xor-hash the flat position with a Knuth
            multiplicative hash before the modulo to break structured-position
            bias in replica selection.

    Inputs:
        expert_indices: Output physical expert IDs.
            Shape: [num_tokens, n_experts_per_tok].
        expert_indices_log: Output logical expert IDs for EPLB histogram.
            Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights.
            Shape: [num_tokens, n_experts_per_tok].
        expert_scores: Input routing scores.
            Shape: [num_tokens, n_routed_experts].
        expert_bias: Per-expert correction bias used for selection only.
        logcnt: Per-(layer, logical) replica count.
            Shape: [num_layers, num_log].
        log2phy: Per-(layer, logical, replica) physical-ID table.
            Shape: [num_layers, num_log, max_replicas].
        layer_idx: Rank-1 scalar tensor carrying the current MoE layer index.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
    """

    def load_scores[
        width: Int
    ](coords: Coord) {var expert_scores} -> SIMD[scores_type, width]:
        comptime assert (
            coords.rank == 2
        ), "the expert-scores lambda contract is rank 2"
        return expert_scores.load[width=width](coords)

    single_group_router_eplb[
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        norm_weights=norm_weights,
        num_log=num_log,
        max_replicas=max_replicas,
        hash_decorrelate=hash_decorrelate,
    ](
        expert_indices,
        expert_indices_log,
        expert_weights,
        expert_scores.layout,
        load_scores,
        expert_bias,
        logcnt,
        log2phy,
        layer_idx,
        routed_scaling_factor,
        context,
    )


def single_group_router_eplb[
    scores_type: DType,
    bias_type: DType,
    ScoresInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord) -> SIMD[scores_type, width],
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    norm_weights: Bool,
    num_log: Int,
    max_replicas: Int,
    hash_decorrelate: Bool,
](
    expert_indices: TileTensor[mut=True, .int32, ...],
    expert_indices_log: TileTensor[mut=True, .int32, ...],
    expert_weights: TileTensor[mut=True, scores_type, ...],
    scores_layout: Some[TensorLayout],
    scores_input_fn: ScoresInputFnType,
    expert_bias: TileTensor[bias_type, ...],
    logcnt: TileTensor[.int32, ...],
    log2phy: TileTensor[.int32, ...],
    layer_idx: TileTensor[.int32, ...],
    routed_scaling_factor: Float32,
    context: DeviceContext,
) raises:
    """Launches the single-group MoE router with EPLB log->phy remap on GPU.

    Selects the top n_experts_per_tok experts per token using warp-bitonic sort
    (2 or 3 phases depending on warp size), then remaps each selected logical
    expert ID to a physical expert ID via the per-layer logcnt and log2phy
    tables. One block is launched per token.

    Parameters:
        scores_type: DType of the routing scores and output weights.
        bias_type: DType of the expert correction bias.
        ScoresInputFnType: Type of the closure that loads the routing
            scores (inferred).
        n_routed_experts: Total number of routed experts.
        n_experts_per_tok: Experts selected per token, must be a power of two.
        norm_weights: If True, normalize selected weights to sum to 1 before
            applying routed_scaling_factor.
        num_log: Number of logical experts per layer.
        max_replicas: Maximum number of physical replicas per logical expert.
        hash_decorrelate: If True, xor-hash the flat position with a Knuth
            multiplicative hash before the modulo to break structured-position
            bias in replica selection.

    Inputs:
        expert_indices: Output physical expert IDs.
            Shape: [num_tokens, n_experts_per_tok].
        expert_indices_log: Output logical expert IDs for EPLB histogram.
            Shape: [num_tokens, n_experts_per_tok].
        expert_weights: Output expert weights.
            Shape: [num_tokens, n_experts_per_tok].
        scores_layout: Layout of the routing scores. Shape:
            [num_tokens, n_routed_experts].
        scores_input_fn: Closure that loads the score at a
            `[token, expert]` coordinate. It runs on the device, so it
            must copy what it captures.
        expert_bias: Per-expert correction bias used for selection only.
        logcnt: Per-(layer, logical) replica count.
            Shape: [num_layers, num_log].
        log2phy: Per-(layer, logical, replica) physical-ID table.
            Shape: [num_layers, num_log, max_replicas].
        layer_idx: Rank-1 scalar tensor carrying the current MoE layer index.
        routed_scaling_factor: Scalar multiplied into every output weight.
        context: The device context.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Single group router (EPLB) is only supported on GPU"

    var num_tokens = Int(scores_layout.shape[0]())
    if num_tokens == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "moe.single.group.router.eplb", task_id=Int(gpu_ctx.device().id)
    ):
        comptime num_threads = n_routed_experts

        comptime kernel = single_group_router_eplb_kernel[
            scores_type,
            bias_type,
            expert_indices.LayoutType,
            expert_indices_log.LayoutType,
            expert_weights.LayoutType,
            type_of(scores_layout),
            expert_bias.LayoutType,
            logcnt.LayoutType,
            log2phy.LayoutType,
            layer_idx.LayoutType,
            n_routed_experts,
            n_experts_per_tok,
            norm_weights,
            num_threads,
            num_log,
            max_replicas,
            hash_decorrelate,
            ScoresInputFnType=ScoresInputFnType,
        ]

        gpu_ctx.enqueue_function[kernel](
            expert_indices,
            expert_indices_log,
            expert_weights,
            expert_bias,
            logcnt,
            log2phy,
            layer_idx,
            routed_scaling_factor,
            execution_config=pdl_launch_config(
                grid_dim=num_tokens,
                block_dim=num_threads,
                pdl_level=PDLLevel(1),
            ),
            host_args=(scores_input_fn,),
        )


@inline(.always)
def _pick_replica[
    max_replicas: Int,
    hash_decorrelate: Bool,
    K: Int,
](log: Int, cnt: Int, n: Int, k: Int,) -> Int:
    """Deterministic replica picker. cnt is ignored when max_replicas == 1."""
    comptime if max_replicas == 1:
        return 0
    else:
        comptime HASH_C = UInt32(2654435761)  # Knuth golden ratio
        var pos: UInt32 = UInt32(n) * UInt32(K) + UInt32(k)
        comptime if hash_decorrelate:
            pos = pos ^ (UInt32(log) * HASH_C)
        return Int(pos % UInt32(cnt))


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tile_tokens * K))
)
@__name(
    t"eplb_remap_kernel_n{num_log}_r{max_replicas}_k{K}_t{tile_tokens}_h{Int(hash_decorrelate)}",
)
def eplb_remap_kernel[
    PhyIdxLayoutType: TensorLayout,
    RouterIdxLayoutType: TensorLayout,
    LogcntLayoutType: TensorLayout,
    Log2phyLayoutType: TensorLayout,
    LayerIdxLayoutType: TensorLayout,
    num_log: Int,
    max_replicas: Int,
    K: Int,  # topK experts per token
    tile_tokens: Int,  # rows of router_idx per block; threads/block = tile_tokens * K
    hash_decorrelate: Bool,
](
    phy_idx: TileTensor[mut=True, .int32, PhyIdxLayoutType, MutAnyOrigin],
    router_idx: TileTensor[.int32, RouterIdxLayoutType, ImmAnyOrigin],
    logcnt: TileTensor[.int32, LogcntLayoutType, ImmAnyOrigin],
    log2phy: TileTensor[.int32, Log2phyLayoutType, ImmAnyOrigin],
    layer_idx: TileTensor[.int32, LayerIdxLayoutType, ImmAnyOrigin],
):
    """Fused EPLB per tile_token rows of router idx; one thread per (n,k) element.
    Each block cooperatively caces the current layer's logcnt and log2phy slices in
    SMEM, then every thread does: HBM-load logical id -> SMEM-looup cnt -> int mod -> SMEM-Lookup phy id
    -> HBM-store.

    Portable across all hardwares.

    Optimality of choosing : hash_decorrelate=True xor-hashes the flat position with a
    Knuth multiplicative hash of the logical id before the modulo, breaking
    structured position-vs-cnt alignment without warp ops.

    Parameters:
        PhyIdxLayoutType: `TensorLayout` of the `phy_idx` output tensor.
        RouterIdxLayoutType: `TensorLayout` of the `router_idx` input tensor.
        LogcntLayoutType: `TensorLayout` of the `logcnt` input tensor.
        Log2phyLayoutType: `TensorLayout` of the `log2phy` input tensor.
        LayerIdxLayoutType: `TensorLayout` of the `layer_idx` input tensor.
        num_log: Number of logical experts per MoE layer.
        max_replicas: Maximum number of physical replicas per logical expert.
        K: Number of top-K experts selected per token. Must be a power of
            two so `tid % K` is a bitmask.
        tile_tokens: Number of `router_idx` rows processed per block. Block
            size is `tile_tokens * K` threads.
        hash_decorrelate: If `True`, xor-hash the flat position with a Knuth
            multiplicative hash of the logical id before the modulo to break
            structured-position bias. If `False`, use plain `pos % cnt`.

    Args:
        phy_idx: Output `[num_tokens, K]` tensor of physical expert IDs after
            EPLB remap.
        router_idx: Input `[num_tokens, K]` tensor of logical expert IDs from
            the gate.
        logcnt: Input `[num_moe_layers, num_log]` tensor of replica counts per
            (layer, logical expert).
        log2phy: Input `[num_moe_layers, num_log, max_replicas]` tensor of
            physical-id lookup table entries.
        layer_idx: Input rank-1 `[1]` scalar tensor carrying the current MoE
            layer index.
    """

    comptime assert phy_idx.flat_rank == 2
    comptime assert router_idx.flat_rank == 2
    comptime assert logcnt.flat_rank == 2
    comptime assert log2phy.flat_rank == 3
    comptime assert layer_idx.flat_rank == 1

    comptime assert (
        router_idx.static_shape[1] == K
    ), "router_idx.static_shape[1] must equal K"
    comptime assert (
        phy_idx.static_shape[1] == K
    ), "phy_idx.static_shape[1] must equal K"
    comptime assert (
        logcnt.static_shape[1] == num_log
    ), "logcnt.static_shape[1] must equal num_log"
    comptime assert (
        log2phy.static_shape[1] == num_log
    ), "log2phy.static_shape[1] must equal num_log"
    comptime assert (
        log2phy.static_shape[2] == max_replicas
    ), "log2phy.static_shape[2] must equal max_replicas"
    comptime assert (
        K.is_power_of_two()
    ), "K must be a power of two so (tid % K) is a bitmask"

    comptime BLOCK_THREADS = tile_tokens * K
    comptime HASH_C = UInt32(
        2654435761
    )  # Knuth golden-ratio multiplicative hash

    var tid = thread_idx.x

    @__address_space(.shared)
    var smem_cnt_storage = Array[Int32, num_log](uninitialized=True)
    var smem_cnt = smem_cnt_storage.unsafe_ptr()

    @__address_space(.shared)
    var smem_phy_storage = Array[Int32, num_log * max_replicas](
        uninitialized=True
    )
    var smem_phy = smem_phy_storage.unsafe_ptr()

    # Release right after the wait; dependents wait for this kernel to finish
    # before they read what it writes (see `PDL`).
    with PDL[overlap_at_beginning=True]():
        # Broadcast scalar layer index. Every thread reads the same address →
        # one HBM transaction, hot in L1 for the rest of the block.
        var Lidx = Int(layer_idx[Idx[0]][0])

        # Cooperative SMEM load of (logcnt, log2phy) slice for layer Lidx.
        # BLOCK_THREADS threads cover num_log entries; unrolled at comptime.
        comptime for off in range(ceildiv(num_log, BLOCK_THREADS)):
            var i = tid + off * BLOCK_THREADS
            if i < num_log:
                # logcnt only matters for the round-robin path.
                comptime if max_replicas > 1:
                    smem_cnt.unsafe_offset(i)[] = Int32(logcnt[Lidx, i][0])
                comptime for r in range(max_replicas):
                    smem_phy.unsafe_offset(i * max_replicas + r)[] = Int32(
                        log2phy[Lidx, i, r][0]
                    )
        barrier()

        # Per element remap, One thread = one (n,k)
        var token_in_block, k = divmod(tid, K)
        var n = block_idx.x * tile_tokens + token_in_block
        var N = Int(phy_idx.dim(0))

        if n < N:
            var log = Int(router_idx[n, k][0])

            comptime if max_replicas == 1:
                # Pure permutation: cnt is always 1, r is always 0.
                # No cnt lookup, no modulo, no hash.
                var phy = Int32(smem_phy.unsafe_offset(log)[])
                phy_idx.store((n, k), phy)
            else:
                # Permutation + round-robin replica picker.
                var cnt = Int(smem_cnt.unsafe_offset(log)[])
                var pos: UInt32 = UInt32(n) * UInt32(K) + UInt32(k)

                comptime if hash_decorrelate:
                    # XOR-hash to break structured-position bias against `cnt`.
                    pos = pos ^ (UInt32(log) * HASH_C)

                var r = Int(pos % UInt32(cnt))
                var phy = Int32(
                    smem_phy.unsafe_offset(log * max_replicas + r)[]
                )
                phy_idx.store((n, k), phy)


@inline(.always)
def eplb_remap[
    num_log: Int,
    max_replicas: Int,
    K: Int,
    hash_decorrelate: Bool,
](
    phy_idx: TileTensor[mut=True, .int32, ...],  # [N, K] output
    router_idx: TileTensor[.int32, ...],  # [N, K] logical ids
    logcnt: TileTensor[.int32, ...],  # [L, num_log]
    log2phy: TileTensor[.int32, ...],  # [L, num_log, max_replicas]
    layer_idx: TileTensor[.int32, ...],  # rank-1 [1] scalar
    context: DeviceContext,
) raises:
    """Launch the fused EPLB log->phy remap on GPU.

    One block per tile_tokens rows of router_idx; one thread per
    (n, k) element.

    Parameters:
        num_log: Number of logical experts per layer.
        max_replicas: Maximum physical replicas per logical expert.
        K: Top-K experts per token. Must be a power of two.
        hash_decorrelate: If True, xor-hash the position before the modulo
            to break structured-position bias in replica selection. If False,
            preserves the exact pos % cnt semantics of the legacy chain.

    Args:
        phy_idx: Output physical expert ids. Shape: [num_tokens, K].
        router_idx: Input logical expert ids from the gate.
            Shape: [num_tokens, K].
        logcnt: Per-(layer, logical) replica count.
            Shape: [num_moe_layers, num_log].
        log2phy: Per-(layer, logical, replica) physical-id table.
            Shape: [num_moe_layers, num_log, max_replicas].
        layer_idx: Rank-1 scalar tensor of shape [1] carrying the current
            MoE layer index. Sits on the same device as router_idx.
        context: DeviceContext.
    """
    comptime assert (
        context.target.is_gpu()
    ), "EPLB remap kernel is only supported on GPU"

    if router_idx.dim(0) == 0:
        return

    var gpu_ctx = context

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "moe.eplb.remap", task_id=Int(gpu_ctx.device().id)
    ):
        # Target ~128 threads/block. Divides cleanly into NVIDIA warp=32,
        # AMD wave=64, and Apple SIMD=32 so no lanes idle from divisibility.
        # tile_tokens scales with K so block_dim stays ≈128 regardless of model.
        comptime tile_tokens = 128 // K if K <= 128 else 1

        comptime kernel = eplb_remap_kernel[
            phy_idx.LayoutType,
            router_idx.LayoutType,
            logcnt.LayoutType,
            log2phy.LayoutType,
            layer_idx.LayoutType,
            num_log,
            max_replicas,
            K,
            tile_tokens,
            hash_decorrelate,
        ]

        gpu_ctx.enqueue_function[kernel](
            phy_idx,
            router_idx,
            logcnt,
            log2phy,
            layer_idx,
            execution_config=pdl_launch_config(
                grid_dim=ceildiv(Int(router_idx.dim(0)), tile_tokens),
                block_dim=tile_tokens * K,
                pdl_level=PDLLevel(1),
            ),
        )
