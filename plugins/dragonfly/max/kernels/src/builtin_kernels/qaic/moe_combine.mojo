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
#
# `moe.combine` (V1) for dragonfly (QAIC/NPU).
#
# Fused MoE weighted-sum combine: for each token, sum the `top_k` expert
# outputs weighted by the router weights,
#
#   out[t, h] = sum_{k=0}^{top_k-1} router_weight[t, k] * expert_out[t, k, h]
#
# accumulating in float32 and down-casting to float16 on store (matches
# `mo.reduce.add`'s acc_dtype; more accurate than the fp16 stepwise `split`
# sum this replaces). Replaces `max.nn.legacy.moe.MoE.__call__`'s router-weight
# combine, which upstream is `unsqueeze(router_weight, 1) @ down_projs`
# (`mo.batch_matmul`, an M==1 GEMV that dispatches ~one kernel/token on dragonfly).
# One dispatch per call regardless of token count.
#
# Structured like `RowReduce` in `reduce.mojo`: a per-token HVX core
# (vectorized over the contiguous `hidden` axis, `unroll`-way unrolled + a
# scalar tail), tokens tiled across the 16 NSP cores and, within a core,
# across the 4 compute threads, staged through the double-buffered `DMAOps` /
# `DoubleBufferState` VTCM pipeline the reduce/softmax kernels use. The big
# `expert_out` slab (top_k*hidden per token) is DMA-staged into VTCM; the tiny
# `router_weight` (top_k scalars per token) is read directly from its DDR arg
# pointer (same direct-DDR read as `moe_create_indices`).

from qaic_max import NPUExecutionConfiguration

from qaic_max.vtcm import VTCMAllocator
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)

from std.collections import Array
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import size_of, simd_width_of
from std.utils import StaticTuple

from ._device import DRAGONFLY
from .declarative import LaunchConfig, _num_cores
from .utils import DoubleBufferState, DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from .softmax.only_softmax import get_unroll_factor

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable


comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


# ===-----------------------------------------------------------------------===#
# Per-token combine core.
# ===-----------------------------------------------------------------------===#


@align(128)
struct CombineRow[
    dtype: DType,
    acc_dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
    weight_dtype: DType = dtype,
    out_dtype: DType = dtype,
]:
    """Combines one token's `top_k` expert-output rows into one output row.

    `out[h] = sum_k weights[k] * expert[k, h]`, vectorized over the contiguous
    `hidden` axis. Mirrors `RowReduce.reduce_row`'s unrolled-accumulator +
    tail loop, but each hidden lane is an independent output (no horizontal
    reduce), so the `unroll` accumulators map to distinct hidden sub-blocks and
    are stored separately. Accumulation runs in `acc_dtype` (float32); the
    rows are `dtype`, the weights `weight_dtype` and the output `out_dtype`.

    A term whose weight is exactly 0 is skipped, not added as `0 * expert`:
    under expert parallelism the rows of experts this device does not own
    are never written and carry a zero weight, and `0 * NaN` would poison
    the sum. For finite rows skipping is bit-exact: the fused combine's
    vector form of the same sum is checked bit for bit against its
    unskipped loop on device (`run_skip_zero_ab_case` in
    `test_ffn_mega_moe.mojo`).
    """

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    var hidden: Int
    var hw_width_elems: Int
    var unrolled_elems: Int

    @inline(.always)
    def __init__(out self, hidden: Int):
        self.hidden = hidden
        self.hw_width_elems = (hidden // Self.width) * Self.width
        self.unrolled_elems = (
            hidden // Self.unrolled_size
        ) * Self.unrolled_size

    # `hexagon_hvx` is load-bearing: inlining this per-token core into the tile
    # loop hangs the dragonfly JIT (same constraint as `RowReduce.reduce_row`).
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def combine(
        self,
        out_ptr: Pointer[Scalar[Self.out_dtype], MutUnsafeAnyOrigin],
        expert_ptr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        weights_ptr: ImmPointer[Scalar[Self.weight_dtype], _],
        top_k: Int,
    ):
        comptime AccVec = SIMD[Self.acc_dtype, Self.width]

        # Unrolled main loop: `unroll` independent hidden sub-blocks in flight.
        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            var acc: StaticTuple[AccVec, Self.unroll] = {fill = AccVec(0)}

            for e in range(top_k):
                var w_e = weights_ptr.unsafe_offset(e)[]
                if w_e == 0:
                    continue
                var w = AccVec(w_e.cast[Self.acc_dtype]())
                comptime for u in range(Self.unroll):
                    var vec = expert_ptr.unsafe_load[Self.width](
                        e * self.hidden + i + u * Self.width
                    ).cast[Self.acc_dtype]()
                    acc[u] = acc.get[u]() + w * vec

            comptime for u in range(Self.unroll):
                out_ptr.unsafe_store[Self.width](
                    i + u * Self.width, acc.get[u]().cast[Self.out_dtype]()
                )

        # Leftover full-width blocks.
        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var acc = AccVec(0)
            for e in range(top_k):
                var w_e = weights_ptr.unsafe_offset(e)[]
                if w_e == 0:
                    continue
                var w = AccVec(w_e.cast[Self.acc_dtype]())
                acc = (
                    acc
                    + w
                    * expert_ptr.unsafe_load[Self.width](
                        e * self.hidden + i
                    ).cast[Self.acc_dtype]()
                )
            out_ptr.unsafe_store[Self.width](i, acc.cast[Self.out_dtype]())

        # Scalar tail (hidden % width). Empty for the production hidden=2816
        # (== 44 * 64); exercised only by non-width-multiple test shapes.
        for i in range(self.hw_width_elems, self.hidden):
            var acc = Scalar[Self.acc_dtype](0)
            for e in range(top_k):
                var w_e = weights_ptr.unsafe_offset(e)[]
                if w_e == 0:
                    continue
                acc = (
                    acc
                    + w_e.cast[Self.acc_dtype]()
                    * expert_ptr.unsafe_offset(e * self.hidden + i)[].cast[
                        Self.acc_dtype
                    ]()
                )
            out_ptr.unsafe_offset(i)[] = acc.cast[Self.out_dtype]()


# ===-----------------------------------------------------------------------===#
# Per-tile compute (tokens split across the 4 compute threads).
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _combine_tile[
    dtype: DType,
    weight_dtype: DType,
    out_dtype: DType,
    //,
    acc_dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
](
    out_vtcm: Pointer[Scalar[out_dtype], MutUnsafeAnyOrigin],
    expert_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    weights_ddr: ImmPointer[Scalar[weight_dtype], _],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
    thread_id: UInt32,
):
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var tokens_per_thread = ceildiv(num_tokens, Int(NUM_COMPUTE_THREADS))
    var start_tok = Int(thread_id) * tokens_per_thread
    if start_tok >= num_tokens:
        return

    var end_tok = start_tok + tokens_per_thread
    if end_tok > num_tokens:
        end_tok = num_tokens

    var kernel = CombineRow[
        dtype,
        acc_dtype,
        unroll=unroll,
        weight_dtype=weight_dtype,
        out_dtype=out_dtype,
    ](hidden)

    for t in range(start_tok, end_tok):
        # `expert_out` is staged in VTCM; `router_weight` is read directly from
        # its DDR arg pointer (tiny, never DMA'd, read-only -> hazard-free).
        kernel.combine(
            out_vtcm.unsafe_offset(t * hidden),
            expert_vtcm.unsafe_offset(t * top_k * hidden),
            weights_ddr.unsafe_offset(t * top_k),
            top_k,
        )


# ===-----------------------------------------------------------------------===#
# Multi-NSP double-buffered driver.
# VTCM layout (two equal-per-kind buffers): [ in0 | out0 | in1 | out1 ].
# `in` region holds a tile's expert_out slabs (top_k*hidden per token); `out`
# holds a tile's output rows (hidden per token). Region strides are HVX-aligned
# so vector loads/stores stay aligned; DDR offsets use the dense byte sizes.
# ===-----------------------------------------------------------------------===#


trait ExpertRows:
    """Stages the expert-output rows of a run of tokens from DDR into VTCM."""

    def submit(
        self,
        thread_id: UInt32,
        first_token: Int,
        num_tokens: Int,
        dst: MutPointer[UInt8, _],
    ) -> UInt32:
        """Submits the DMAs that copy the `top_k` rows of each of `num_tokens`
        tokens from `first_token` on into `dst`, token-major and dense.

        Call from the DMA thread only. Returns a handle whose wait covers every
        descriptor submitted.
        """
        ...


@fieldwise_init
struct DenseExpertRows(ExpertRows, TrivialRegisterPassable):
    """Expert outputs already in token-major order: `[tokens, top_k, hidden]`.
    """

    var base: Pointer[UInt8, MutUnsafeUntrackedOrigin]
    var token_bytes: Int
    """Bytes of one token's `top_k` rows."""

    @inline(.always)
    def submit(
        self,
        thread_id: UInt32,
        first_token: Int,
        num_tokens: Int,
        dst: MutPointer[UInt8, _],
    ) -> UInt32:
        return DMAOps.submit_linear(
            thread_id,
            self.base.unsafe_offset(first_token * self.token_bytes),
            UInt32(num_tokens * self.token_bytes),
            dst,
            True,
            0,
        )


def combine_impl[
    dtype: DType,
    //,
    acc_dtype: DType,
    num_cores: Int,
](
    expert_out_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_weight_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    combine_pipeline[dtype=dtype, acc_dtype=acc_dtype, num_cores=num_cores](
        DenseExpertRows(
            expert_out_ddr.unsafe_bitcast[UInt8]().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            top_k * hidden * elem_size,
        ),
        router_weight_ddr,
        output_ddr,
        num_tokens,
        top_k,
        hidden,
    )


def combine_pipeline[
    weight_dtype: DType,
    out_dtype: DType,
    Experts: ExpertRows,
    //,
    dtype: DType,
    acc_dtype: DType,
    num_cores: Int,
](
    experts: Experts,
    router_weight_ddr: ImmPointer[Scalar[weight_dtype], _],
    output_ddr: MutPointer[Scalar[out_dtype], _],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
):
    """Combines every token's `top_k` expert rows, which `experts` stages, into
    `output_ddr`; `combine_impl` with the rows' source and the three dtypes
    left open.

    Parameters:
        weight_dtype: DType of the router weights.
        out_dtype: DType of the combined output.
        Experts: The source of the expert rows.
        dtype: DType of the expert rows.
        acc_dtype: DType the sum accumulates in.
        num_cores: The number of cores the tokens are split over.
    """
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    comptime out_elem_size = size_of[
        out_dtype, target=default_qaic_accelerator()
    ]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    # Partition tokens across NSP cores; spread the remainder one per core.
    var remainder = num_tokens % num_cores
    var tokens_per_core = num_tokens // num_cores

    var tokens_this_core: Int
    var start_token: Int

    if core_id < remainder:
        tokens_this_core = tokens_per_core + 1
        start_token = core_id * (tokens_per_core + 1)
    else:
        tokens_this_core = tokens_per_core
        start_token = (
            remainder * (tokens_per_core + 1)
            + (core_id - remainder) * tokens_per_core
        )

    if tokens_this_core <= 0:
        return

    var weight_base = router_weight_ddr.unsafe_offset(start_token * top_k)
    var out_base = output_ddr.unsafe_offset(start_token * hidden)

    var in_row_bytes = top_k * hidden * elem_size  # expert slab per token
    var out_row_bytes = hidden * out_elem_size  # output row per token
    var per_token_bytes = in_row_bytes + out_row_bytes

    var vtcm = VTCMAllocator()

    # Reserve HVX-alignment slack for the four regions, then size the tile.
    var budget = vtcm.size - 4 * Int(HVX_VECTOR_SIZE)

    assert budget >= 2 * per_token_bytes, "combine: one token too wide for VTCM"

    var max_tokens_per_tile = budget // (2 * per_token_bytes)
    if max_tokens_per_tile > tokens_this_core:
        max_tokens_per_tile = tokens_this_core

    # DDR byte sizes are dense; the allocator HVX-aligns each VTCM region.
    var in_tile_bytes = max_tokens_per_tile * in_row_bytes
    var out_tile_bytes = max_tokens_per_tile * out_row_bytes

    var in_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var out_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    in_buf[0] = vtcm.alloc(in_tile_bytes)
    out_buf[0] = vtcm.alloc(out_tile_bytes)
    in_buf[1] = vtcm.alloc(in_tile_bytes)
    out_buf[1] = vtcm.alloc(out_tile_bytes)

    var num_tiles = ceildiv(tokens_this_core, max_tokens_per_tile)
    var last_tile_tokens = tokens_this_core - max_tokens_per_tile * (
        num_tiles - 1
    )
    var last_out_bytes = UInt32(last_tile_tokens * out_row_bytes)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    # Stage 1: prefetch the first input tile.
    if thread_id == DMA_THREAD:
        var first_tokens = max_tokens_per_tile
        if num_tiles == 1:
            first_tokens = last_tile_tokens

        src_dma_handle[buf.curr] = experts.submit(
            thread_id, start_token, first_tokens, in_buf[buf.curr]
        )

    # Stage 2: pipeline over non-tail tiles.
    #   prefetch tile+1 -> barrier -> combine tile -> barrier -> writeback tile
    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_tokens = max_tokens_per_tile
            if tile == num_tiles - 2:
                prefetch_tokens = last_tile_tokens

            src_dma_handle[buf.next] = experts.submit(
                thread_id,
                start_token + (tile + 1) * max_tokens_per_tile,
                prefetch_tokens,
                in_buf[buf.next],
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _combine_tile[acc_dtype=acc_dtype](
                out_buf[buf.curr].unsafe_bitcast[Scalar[out_dtype]](),
                in_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
                weight_base.unsafe_offset(tile * max_tokens_per_tile * top_k),
                max_tokens_per_tile,
                top_k,
                hidden,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr],
                UInt32(out_tile_bytes),
                out_base.unsafe_bitcast[UInt8]().unsafe_offset(
                    tile * out_tile_bytes
                ),
                True,
                0,
            )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    # Stage 3: tail tile (or the only tile when num_tiles == 1).
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _combine_tile[acc_dtype=acc_dtype](
            out_buf[buf.curr].unsafe_bitcast[Scalar[out_dtype]](),
            in_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
            weight_base.unsafe_offset(
                (num_tiles - 1) * max_tokens_per_tile * top_k
            ),
            last_tile_tokens,
            top_k,
            hidden,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[buf.curr],
            last_out_bytes,
            out_base.unsafe_bitcast[UInt8]().unsafe_offset(
                (num_tiles - 1) * out_tile_bytes
            ),
            True,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


# ===-----------------------------------------------------------------------===#
# JIT entry + host wrapper.
# ===-----------------------------------------------------------------------===#


def combine_kernel[
    dtype: DType,
    //,
    acc_dtype: DType,
    num_cores: Int,
](
    expert_out_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_weight_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
):
    combine_impl[acc_dtype=acc_dtype, num_cores=num_cores](
        expert_out_ddr,
        router_weight_ddr,
        output_ddr,
        num_tokens,
        top_k,
        hidden,
    )


def moe_combine[
    dtype: DType,
    //,
    acc_dtype: DType,
    num_cores: Int,
](
    expert_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    comptime func = combine_kernel[
        dtype=dtype, acc_dtype=acc_dtype, num_cores=num_cores
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        expert_out,
        router_weight,
        output,
        num_tokens,
        top_k,
        hidden,
    )


# ===-----------------------------------------------------------------------===#
# `moe.combine` registration.
#
# The output shape is supplied by the explicit `out_types` at the `ops.custom`
# call site (as `matmul.gelu_gate_up_down_gemv` / `moe.create.indices` do), so
# no `@extensibility.register_shape_function` is needed.
# ===-----------------------------------------------------------------------===#


@extensibility.register("moe.combine", DRAGONFLY)
struct MoeCombineOp:
    """Sums each token's `top_k` expert outputs weighted by its router weights:
    `output[t, h] = sum_k router_weight[t, k] * expert_out[t, k, h]`, with a
    float32 accumulator.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        expert_out: Some[Tensor],
        router_weight: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on one core per token, up to every core, with every
        thread of each core; the device body splits the tokens among them.

        Raises:
            If `expert_out` isn't `[tokens, top_k, hidden]` and `router_weight`
            `[tokens, top_k]` for a `[tokens, hidden]` output.
        """
        var num_tokens = Int(output.shape()[0].value())
        var hidden = Int(output.shape()[1].value())
        var top_k = Int(expert_out.shape()[1].value())
        if (
            Int(expert_out.shape()[0].value()) != num_tokens
            or Int(expert_out.shape()[2].value()) != hidden
        ):
            raise Error(
                "moe.combine: expert_out must be [tokens, top_k, hidden] for a"
                " [tokens, hidden] output"
            )
        if (
            Int(router_weight.shape()[0].value()) != num_tokens
            or Int(router_weight.shape()[1].value()) != top_k
        ):
            raise Error(
                "moe.combine: router_weight must be [tokens, top_k] for a"
                " [tokens, top_k, hidden] expert_out"
            )
        return LaunchConfig(num_cores=_num_cores(num_tokens))

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        expert_out: Some[Input & TileTensorable],
        router_weight: Some[Input & TileTensorable],
    ):
        comptime assert (
            type_of(output).rank == 2
            and type_of(expert_out).rank == 3
            and type_of(router_weight).rank == 2
        ), "moe.combine: output, expert_out and router_weight are 2D, 3D, 2D"
        comptime assert (
            type_of(output).dtype == DType.float16
            and type_of(expert_out).dtype == DType.float16
            and type_of(router_weight).dtype == DType.float16
        ), "moe.combine: float16 only"
        var num_tokens = Int(output.shape()[0].value())
        var hidden = Int(output.shape()[1].value())
        var top_k = Int(expert_out.shape()[1].value())
        comptime T = Pointer[Scalar[DType.float16], MutUnsafeAnyOrigin]
        # The output is mutable already; `rebind` only names its concrete
        # pointer type.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `combine_impl` takes untracked-origin pointers,
        # immutable for its inputs.
        # Splitting the tokens over every core leaves cores past `num_tokens`
        # idle, so the kernel runs only on the cores `execute_configuration`
        # asks for.
        combine_impl[acc_dtype=DType.float32, num_cores=DRAGONFLY_NUM_CORES](
            rebind[T](
                expert_out.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                router_weight.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            num_tokens,
            top_k,
            hidden,
        )
