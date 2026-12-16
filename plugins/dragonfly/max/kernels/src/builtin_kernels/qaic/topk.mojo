# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from qaic_max import NPUExecutionConfiguration

from qaic_std.vtcm import VTCMAllocator
from qaic_std.target import (
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from std.math import iota, max, min
from std.sys import align_of, masked_load, size_of, simd_width_of
from std.utils.numerics import min_or_neg_inf

from ._device import DRAGONFLY
from .softmax.exp import pred
from .softmax.reduce import reduce_max
from qaic_max.sync import sync_threads
from .utils import DRAGONFLY_NUM_CORES
from qaic_std.dma import DMAOps

comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


# ===--------------------------------------------------------------------------===
# NSP row partition (remainder-balanced, mirrors softmax.mojo:194-209).
# ===--------------------------------------------------------------------------===


@inline(.always)
def _core_row_range(
    core_id: Int, num_rows: Int, active_nsps: Int
) -> Tuple[Int, Int]:
    var remainder = num_rows % active_nsps
    var rows_per_core = num_rows // active_nsps
    var rows_this_core: Int
    var start_row: Int
    if core_id < remainder:
        rows_this_core = rows_per_core + 1
        start_row = core_id * (rows_per_core + 1)
    else:
        rows_this_core = rows_per_core
        start_row = (
            remainder * (rows_per_core + 1)
            + (core_id - remainder) * rows_per_core
        )
    return rows_this_core, start_row


# ===--------------------------------------------------------------------------===
# Per-row K-fold topK.
#
# K passes, each pass:
#   Phase 1 — vectorized reduce_max over N elements → scalar max_val
#   Phase 2 — vectorized early-exit scan: chunk == max_val, then the
#              smallest matching lane index of that chunk → max_idx
#   Overwrite row_in[max_idx] = NEG_INF to exclude from next pass.
#
# Phase 2 cost: ≤ ⌈N/w⌉ HVX compare ops + one select and min-reduce, so
# the algorithm scales for any N without degrading to O(N) scalar.
# ===--------------------------------------------------------------------------===


@inline(.always)
def _topk_row[
    dtype: DType, width: Int
](
    row_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_val: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    n: Int,
    k: Int,
):
    var aligned_n = (n // width) * width
    var has_tail = aligned_n < n
    var tail_mask = pred[width](n - aligned_n)

    for ki in range(k):
        # Phase 1: vectorized reduce_max.
        var acc = SIMD[dtype, width](min_or_neg_inf[dtype]())
        for i in range(0, aligned_n, width):
            acc = max(acc, row_in.unsafe_load[width](i))
        if has_tail:
            acc = max(
                acc,
                masked_load[
                    dtype=dtype,
                    size=width,
                    alignment=align_of[dtype](),
                ](
                    addr=row_in.unsafe_offset(aligned_n),
                    mask=tail_mask,
                    passthrough=SIMD[dtype, width](min_or_neg_inf[dtype]()),
                ),
            )
        # All lanes of the returned vector hold the same max value; [0] extracts scalar.
        var max_val = reduce_max(acc)[0]

        # Phase 2: vectorized first-position scan with early-exit.
        # chunk.eq(max_val) does element-wise equality → SIMD[bool, width].
        # reduce_or() is a horizontal OR (rotate-based) to skip non-matching
        # chunks in O(1); the first matching lane is the smallest lane index
        # the match selects, which a scalar scan of the lanes (one predicate
        # extract each) costs many times more to find.
        var max_idx = 0
        var found = False
        for chunk_start in range(0, aligned_n, width):
            var chunk = row_in.unsafe_load[width](chunk_start)
            var eq = chunk.eq(max_val)
            if eq.reduce_or():
                var lanes = eq.select(
                    iota[DType.int16, width](),
                    SIMD[DType.int16, width](width),
                )
                max_idx = chunk_start + Int(lanes.reduce_min())
                found = True
                break
        if not found and has_tail:
            for i in range(aligned_n, n):
                if row_in.unsafe_load(i) == max_val:
                    max_idx = i
                    break

        row_val.unsafe_store(ki, max_val)
        row_idx.unsafe_store(ki, Int32(max_idx))
        row_in.unsafe_store(max_idx, min_or_neg_inf[dtype]())


# ===--------------------------------------------------------------------------===
# Device kernel: simple DMA-tile loop (load → compute → write).
#
# No double-buffering: K-fold requires 2K VTCM passes per tile, so compute
# completely dominates DMA time. Overlapping DMA with compute would add barrier
# complexity for negligible gain.
#
# Thread assignment: the DMA thread (`DMA_THREAD`) owns all DMA and the
# int32→int64 scalar widen. Each compute thread owns the rows where
# `row % NUM_COMPUTE_THREADS == thread_id`. Both counts are target-derived, so
# neither may be spelled as a literal here. No cross-thread coordination during
# compute — rows are independent.
# ===--------------------------------------------------------------------------===


def topk_kernel[
    dtype: DType
](
    input_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    values_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    indices_ddr: Pointer[Int64, MutUnsafeAnyOrigin],
    num_rows: Int,
    n: Int,
    k: Int,
    active_nsps: Int,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, active_nsps
    )
    if rows_this_core <= 0:
        return

    var vtcm = VTCMAllocator()
    var in_row_bytes = n * elem_size
    var bytes_per_row = in_row_bytes + k * elem_size + k * 4

    assert in_row_bytes <= vtcm.size // 2, "QAIC topK: row too wide for VTCM"

    # Reserve alignment headroom: `idx_scratch` aligns up to 4 B (<=3 B) below,
    # so a packed tile can end a few bytes past `vtcm.size // bytes_per_row`.
    var usable = vtcm.size - 4
    var max_tile_rows = max(1, usable // bytes_per_row)
    if max_tile_rows > rows_this_core:
        max_tile_rows = rows_this_core

    var in_scratch = vtcm.alloc(max_tile_rows * in_row_bytes)
    # Both trailing regions pack tight: only their element alignment is needed.
    var val_scratch = vtcm.alloc[alignment=align_of[dtype]()](
        max_tile_rows * k * elem_size
    )
    var idx_scratch = vtcm.alloc[Int32, align_of[Int32]()](max_tile_rows * k)

    var tile_start = 0
    while tile_start < rows_this_core:
        var tile_rows = min(max_tile_rows, rows_this_core - tile_start)
        var abs_start = start_row + tile_start

        # DMA in: load tile_rows rows of N elements from DDR into VTCM.
        if thread_id == DMA_THREAD:
            var h = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_offset(abs_start * n).unsafe_bitcast[UInt8](),
                UInt32(tile_rows * in_row_bytes),
                in_scratch,
                True,
                0,
            )
            _ = DMAOps.wait(h)

        sync_threads(thread_id)

        # Compute: each thread owns rows where row % NUM_COMPUTE_THREADS == thread_id.
        if thread_id < UInt32(NUM_COMPUTE_THREADS):
            for row in range(
                Int(thread_id), tile_rows, Int(NUM_COMPUTE_THREADS)
            ):
                _topk_row[dtype, width](
                    in_scratch.unsafe_bitcast[Scalar[dtype]]().unsafe_offset(
                        row * n
                    ),
                    val_scratch.unsafe_bitcast[Scalar[dtype]]().unsafe_offset(
                        row * k
                    ),
                    idx_scratch.unsafe_offset(row * k),
                    n,
                    k,
                )

        sync_threads(thread_id)

        # DMA out values + scalar widen indices, both on DMA thread.
        # DMA out values, then scalar widen indices (on DMA thread).
        # Values DMA: only issue if the transfer is at least one HVX vector
        # (64 bytes). Smaller transfers can stall the DMA controller indefinitely.
        # For tiny outputs (small k or single row), fall back to scalar stores.
        if thread_id == DMA_THREAD:
            var val_bytes = tile_rows * k * elem_size
            var src_val = val_scratch.unsafe_bitcast[Scalar[dtype]]()
            var dst_val = values_ddr.unsafe_offset(abs_start * k)
            var src_idx = idx_scratch
            var dst_idx = indices_ddr.unsafe_offset(abs_start * k)
            if val_bytes >= 64:
                # DMA values (non-blocking), overlap with scalar index widen.
                var vh = DMAOps.submit_linear(
                    thread_id,
                    val_scratch,
                    UInt32(val_bytes),
                    dst_val.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                # int32 VTCM → int64 DDR scalar widen, concurrent with values DMA.
                for i in range(tile_rows * k):
                    dst_idx.unsafe_store(
                        i, src_idx.unsafe_load(i).cast[.int64]()
                    )
                _ = DMAOps.wait(vh)
            else:
                # Scalar fallback: write values and widen indices without DMA.
                for i in range(tile_rows * k):
                    dst_val.unsafe_store(i, src_val.unsafe_load(i))
                    dst_idx.unsafe_store(
                        i, src_idx.unsafe_load(i).cast[.int64]()
                    )

        tile_start += tile_rows


# ===--------------------------------------------------------------------------===
# Host dispatch.
#
# effective_nsps = min(DRAGONFLY_NUM_CORES, max(1, num_rows)) collapses to 1 NSP for
# decode (num_rows == 1) and scales to the target's core count for prefill. No
# idle NSPs at any seq_len, and — because the kernel derives each core's row
# range from this same value — no rows assigned to a core that does not exist.
# ===--------------------------------------------------------------------------===


def topk[
    dtype: DType
](
    input_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    values_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    indices_ddr: Pointer[Int64, MutUnsafeAnyOrigin],
    num_rows: Int,
    n: Int,
    k: Int,
    ctx: DeviceContext,
) raises:
    var effective_nsps = min(DRAGONFLY_NUM_CORES, max(1, num_rows))
    comptime func = topk_kernel[dtype=dtype]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=effective_nsps),
        compiled,
        input_ddr,
        values_ddr,
        indices_ddr,
        num_rows,
        n,
        k,
        effective_nsps,
    )


# ===--------------------------------------------------------------------------===
# `mo.top_k` registration.
#
# Asserts: trailing axis only (non-trailing breaks linear DMA transfers),
# k >= 1 and k <= n. Both are correctness preconditions: K-fold runs k
# max-extraction passes, so k > n would re-select already-consumed (-inf)
# entries and emit garbage indices.
#
# TODO: K-fold is O(k*n), asymptotically worse than a bitonic sort
# (O(n*log^2 n)) for large k; a sort-based path for the k >> 1 regime is not
# yet implemented. That is a performance concern only, not a correctness
# bound — do NOT reinstate a `k <= n // 8` guard, it spuriously aborts correct
# small-N callers (e.g. the gemma4 MoE router with n=8, k=2).
# ===--------------------------------------------------------------------------===


# `TopKOp` in `declarative.mojo` registers `mo.top_k`. To roll back, restore
# `@extensibility.register("mo.top_k", DRAGONFLY)` here and remove `TopKOp`'s.
struct TopK:
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        values: Some[Output & Tensor],
        indices: Some[Output & Tensor],
        input: Some[Input & Tensor],
        k: Scalar,
        axis: Scalar,
        sorted: Scalar[DType.bool],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(values), TileTensorable)
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(values).dtype
        comptime rank = type_of(values).rank
        comptime assert type_of(indices).rank == rank
        comptime assert type_of(input).rank == rank
        var norm_axis = Int(axis)
        if norm_axis < 0:
            norm_axis += rank
        assert norm_axis == rank - 1, "QAIC topK: only trailing-axis supported"

        var k_val = Int(k)
        var n = Int(input.shape()[rank - 1].value())
        var num_rows = 1
        comptime for i in range(rank - 1):
            num_rows *= Int(input.shape()[i].value())

        assert k_val >= 1, "QAIC topK: K must be >= 1"
        assert k_val <= n, "QAIC topK: K must be <= N"

        topk[dtype=dtype](
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            values.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
            indices.to_tile_tensor[DType.int64]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            num_rows,
            n,
            k_val,
            ctx,
        )
