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
"""Group normalization for the Dragonfly NPU backend.

Implements the `mo.reduce.group_norm` custom op for inputs with shape
`[N, C, *spatial]`. Each `(batch, group)` pair is one contiguous normalization
row, where:

    group_size = channels_per_group * spatial

The kernel computes mean, direct squared-deviation variance, and affine output
in three passes. Input, output, gamma, and beta use the storage dtype, while
reductions, normalization, and affine arithmetic use FP32. Gamma and beta are
indexed by absolute channel.

Rows are partitioned across NSP cores; a core owns each complete row assigned
to it. Every active core stages full gamma and beta vectors in VTCM once.

Rows that fit the complete-row VTCM layout use the normal kernel. It moves
tiles of complete rows through ping-pong input and output regions, and each
HVX thread owns complete rows from the current tile.

Larger rows use a separately launched sequential streaming kernel. After gamma
and beta staging, it reserves one VTCM input region and one VTCM output region.
For each row, the DMA thread transfers one chunk into the input region and
waits for completion before compute threads process it. Mean and variance
accumulate FP32 partial sums across chunks and HVX threads. The affine pass
streams chunks again, writes transformed values to the output region, and
waits for each output transfer before reusing that region. No statistical
reduction crosses NSP-core boundaries.
"""

import extensibility

from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator
from std.collections import Array
from std.math import align_up, ceildiv, rsqrt
from std.sys import (
    align_of,
    masked_load,
    masked_store,
    simd_width_of,
    size_of,
)
from std.utils import StaticTuple

from qaic_max.sync import sync_threads
from ._device import DRAGONFLY
from .softmax.exp import pred
from .softmax.only_softmax import get_unroll_factor
from .softmax.reduce import reduce_add, reduce_tuple
from .utils import DoubleBufferState, DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps


comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@align(128)
struct GroupNorm3Pass[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
]:
    """Computes three-pass GroupNorm for complete rows and streamed row ranges.

    A GroupNorm row represents one contiguous `(batch, group)` block:

        group_size = channels_per_group * spatial

    with elements ordered as:

        [channel 0 spatial values]
        [channel 1 spatial values]
        ...
        [channel channels_per_group - 1 spatial values]

    `pass1` returns an FP32 sum over its input range. `pass2` returns the FP32
    sum of squared deviations from the supplied mean. For complete rows, these
    values can be normalized directly; for streamed ranges, the caller combines
    per-thread and per-chunk partials before normalizing.

    `pass3` applies the channel-wise affine transform over a row-relative range:

        output = gamma[channel] * (input - mean) * inv_std + beta[channel]

    A range may begin or end within a channel. `pass3` therefore splits it at
    channel boundaries so every segment uses the correct absolute gamma and beta
    values.

    Input, gamma, beta, and output use `dtype`, normally `float16`. Reduction,
    normalization, and affine arithmetic remain `float32`; results are narrowed
    only when stored.
    """

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    # GroupNorm dimensions.
    var num_groups: Int
    var channels_per_group: Int
    var spatial: Int
    var group_size: Int
    var epsilon: Float32

    @inline(.always)
    def __init__(
        out self,
        num_groups: Int,
        channels_per_group: Int,
        spatial: Int,
        epsilon: Float32,
    ):
        self.num_groups = num_groups
        self.channels_per_group = channels_per_group
        self.spatial = spatial
        self.group_size = channels_per_group * spatial
        self.epsilon = epsilon

    # ===-------------------------------------------------------------------===
    # Pass 1 : sum over a contiguous range
    # ===-------------------------------------------------------------------===

    @inline(.always)
    def pass1(
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        num_elems: Int,
    ) -> Float32:
        var hw_width_elems = (num_elems // Self.width) * Self.width
        var unrolled_elems = (
            num_elems // Self.unrolled_size
        ) * Self.unrolled_size

        var tail_elems = num_elems - hw_width_elems

        # Independent accumulators reduce dependency chains across unrolled
        # vector loads. Input vectors are converted to fp32 before addition.
        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width], Self.unroll
        ] = {fill = SIMD[.float32, Self.width](0)}

        # Process `Self.unroll` vectors per loop iteration.
        for i in range(0, unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                unrolled_acc[k] += input.unsafe_load[Self.width](
                    i + k * Self.width
                ).cast[.float32]()

        # Combine the independent fp32 vector accumulators.
        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        # Process complete vectors left after the unrolled region.
        for i in range(unrolled_elems, hw_width_elems, Self.width):
            running_acc += input.unsafe_load[Self.width](i).cast[.float32]()

        # Masked tail. Invalid lanes load 0 and therefore contribute 0 to the sum.
        if tail_elems > 0:
            var mask = pred[Self.width](tail_elems)
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )

            running_acc += vec.cast[.float32]()

        # Horizontal fp32 reduction
        return reduce_add(running_acc)[0]

    # ===-------------------------------------------------------------------===
    # Pass 2: squared-deviation sum over a contiguous range
    # ===-------------------------------------------------------------------===

    @inline(.always)
    def pass2(
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        num_elems: Int,
        mean: Float32,
    ) -> Float32:
        var hw_width_elems = (num_elems // Self.width) * Self.width
        var unrolled_elems = (
            num_elems // Self.unrolled_size
        ) * Self.unrolled_size
        var tail_elems = num_elems - hw_width_elems
        var mean_f32 = SIMD[.float32, Self.width](mean)

        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width],
            Self.unroll,
        ] = {fill = SIMD[.float32, Self.width](0)}

        # Compute squared deviations directly in fp32. This avoids the
        # cancellation associated with E[x^2] - E[x]^2.
        for i in range(0, unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var diff = (
                    input.unsafe_load[Self.width](i + k * Self.width).cast[
                        .float32
                    ]()
                    - mean_f32
                )
                unrolled_acc[k] += diff * diff

        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        # Process complete vectors left after the unrolled region.
        for i in range(unrolled_elems, hw_width_elems, Self.width):
            var diff = (
                input.unsafe_load[Self.width](i).cast[.float32]() - mean_f32
            )
            running_acc += diff * diff

        if tail_elems > 0:
            var mask = pred[Self.width](tail_elems)
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var diff = vec.cast[.float32]() - mean_f32
            diff = mask.select(diff, SIMD[.float32, Self.width](0))
            running_acc += diff * diff

        return reduce_add(running_acc)[0]

    # ===-------------------------------------------------------------------===
    # Pass 3: channel-wise affine transformation over a contiguous row range
    # ===-------------------------------------------------------------------===

    @inline(.always)
    def pass3(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        beta: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        global_row: Int,
        row_range_start: Int,
        num_elems: Int,
        mean: Float32,
        inv_std: Float32,
    ):
        # Rows are ordered as:
        #     global_row = batch * num_groups + group_in_image
        #
        # Gamma and beta are shared across batches and indexed by absolute
        # channel. `row_range_start` is relative to this GroupNorm row.
        assert row_range_start >= 0, "group_norm: negative row range offset"
        assert num_elems >= 0, "group_norm: negative affine range length"
        assert (
            row_range_start + num_elems <= self.group_size
        ), "group_norm: affine range extends beyond its row"

        var group_in_image = global_row % self.num_groups
        var channel_base = group_in_image * self.channels_per_group

        # `flat_offset` locates the current element in the complete GroupNorm row.
        # `range_offset` locates the same element in this input/output range.
        var flat_offset = row_range_start
        var range_offset = 0
        var remaining = num_elems

        while remaining > 0:
            # A streamed range can begin/end within a channel. Restrict each
            # segment to one channel so it uses exactly one gamma/beta pair.
            var channel_in_group = flat_offset // self.spatial
            var offset_in_channel = flat_offset % self.spatial
            var channel = channel_base + channel_in_group

            var segment_elems = min(
                remaining,
                self.spatial - offset_in_channel,
            )

            # Gamma and beta contain one value per channel, reused for every
            # spatial element belonging to that channel.
            var gamma_value = Float32(gamma.unsafe_offset(channel)[])
            var beta_value = Float32(beta.unsafe_offset(channel)[])

            # Fold normalization and affine arithmetic into:
            #     output = input * scale + shift
            #
            # where:
            #     scale = inv_std * gamma
            #     shift = beta - mean * scale
            #
            # All arithmetic remains fp32 until the final output store.
            var scale = inv_std * gamma_value
            var shift = beta_value - mean * scale

            var scale_f32 = SIMD[.float32, Self.width](scale)
            var shift_f32 = SIMD[.float32, Self.width](shift)

            # Vector boundaries are per segment rather than per complete channel:
            # the current range may start/end within that channel.
            var segment_unrolled_elems = (
                segment_elems // Self.unrolled_size
            ) * Self.unrolled_size
            var segment_hw_width_elems = (
                segment_elems // Self.width
            ) * Self.width
            var segment_tail_elems = segment_elems - segment_hw_width_elems

            # Process multiple vectors per loop iteration.
            for i in range(
                0,
                segment_unrolled_elems,
                Self.unrolled_size,
            ):
                comptime for k in range(Self.unroll):
                    var offset = range_offset + i + k * Self.width
                    var x = input.unsafe_load[Self.width](offset).cast[
                        .float32
                    ]()

                    output.unsafe_store[Self.width](
                        offset,
                        (x * scale_f32 + shift_f32).cast[Self.dtype](),
                    )

            # Process remaining complete vectors for this channel segment.
            for i in range(
                segment_unrolled_elems,
                segment_hw_width_elems,
                Self.width,
            ):
                var offset = range_offset + i
                var x = input.unsafe_load[Self.width](offset).cast[.float32]()

                output.unsafe_store[Self.width](
                    offset,
                    (x * scale_f32 + shift_f32).cast[Self.dtype](),
                )

            # Masked tail. Gamma and beta are scalar broadcasts, so only the
            # input load and output store require masks.
            if segment_tail_elems > 0:
                var mask = pred[Self.width](segment_tail_elems)
                var tail_offset = range_offset + segment_hw_width_elems

                var x = masked_load[
                    dtype=Self.dtype,
                    size=Self.width,
                    alignment=align_of[Self.dtype](),
                ](
                    addr=input.unsafe_offset(tail_offset),
                    mask=mask,
                    passthrough=SIMD[Self.dtype, Self.width](0),
                )

                var result = (x.cast[.float32]() * scale_f32 + shift_f32).cast[
                    Self.dtype
                ]()

                masked_store[
                    size=Self.width,
                    alignment=align_of[Self.dtype](),
                ](
                    value=result,
                    addr=output.unsafe_offset(tail_offset),
                    mask=mask,
                )

            flat_offset += segment_elems
            range_offset += segment_elems
            remaining -= segment_elems

    # ===-------------------------------------------------------------------===
    # Execute all three passes for one group row
    # ===-------------------------------------------------------------------===

    @inline(.always)
    def __call__(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        beta: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        global_row: Int,
    ):
        var mean = self.pass1(input, self.group_size) / Float32(self.group_size)
        var variance = self.pass2(input, self.group_size, mean) / Float32(
            self.group_size
        )

        # Keep variance, epsilon, and inverse standard deviation in fp32.
        var inv_std = rsqrt(variance + self.epsilon)

        self.pass3(
            output,
            input,
            gamma,
            beta,
            global_row,
            0,
            self.group_size,
            mean,
            inv_std,
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _group_norm[
    dtype: DType,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    global_start_row: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
    thread_id: UInt32,
):
    # Only HVX compute threads process rows. The dedicated DMA thread returns.
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    # Divide the rows in the current VTCM tile among the HVX threads.
    var rows_per_thread = ceildiv(
        num_rows,
        Int(NUM_COMPUTE_THREADS),
    )

    var start_row = Int(thread_id) * rows_per_thread

    if start_row >= num_rows:
        return

    var end_row = start_row + rows_per_thread

    if end_row > num_rows:
        end_row = num_rows

    var group_size = channels_per_group * spatial

    var kernel = GroupNorm3Pass[dtype](
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )

    for local_row in range(start_row, end_row):
        # Input/output pointers refer to the beginning of the current VTCM
        # tile, so this offset is tile-local.
        var row_offset = local_row * group_size

        # Gamma/beta selection must use the row's position in the complete
        # tensor rather than its tile-local position.
        var global_row = global_start_row + local_row

        kernel(
            output.unsafe_offset(row_offset),
            input.unsafe_offset(row_offset),
            gamma,
            beta,
            global_row,
        )


@inline(.always)
def group_norm_impl[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    # Each row is one complete contiguous (batch, group) block.
    var group_size = channels_per_group * spatial
    var num_channels = num_groups * channels_per_group

    # -----------------------------------------------------------------------
    # Partition complete GroupNorm rows across NSP cores.
    # -----------------------------------------------------------------------
    var remainder = num_rows % num_cores
    var rows_per_core = num_rows // num_cores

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

    if rows_this_core <= 0:
        return

    # Rows are contiguous in NCHW layout because each group owns a contiguous
    # span of channels, and each channel owns a contiguous spatial span.
    var input_ddr = input_device_ddr.unsafe_offset(start_row * group_size)
    var output_ddr = output_device_ddr.unsafe_offset(start_row * group_size)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = group_size * elem_size
    var parameter_bytes = num_channels * elem_size

    # VTCM layout: [ full gamma | full beta | out0 | in0 | out1 | in1 ]
    #
    # gamma and beta are loaded once per core. Each row selects its parameter
    # slice using:
    #   c_base = (global_row % num_groups) * channels_per_group
    var gamma_vtcm = vtcm.alloc(num_channels)
    var beta_vtcm = vtcm.alloc(num_channels)

    # Remaining VTCM is divided into four equal HVX-aligned regions:
    var max_tile_stride_bytes = (
        vtcm.remaining() // 4 // Int(HVX_VECTOR_SIZE)
    ) * Int(HVX_VECTOR_SIZE)

    assert (
        max_tile_stride_bytes >= row_bytes
    ), "group_norm: one complete group row does not fit in VTCM"

    var max_rows_per_tile = max_tile_stride_bytes // row_bytes

    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    assert max_rows_per_tile > 0, "group_norm: calculated VTCM tile is empty"

    # Actual bytes transferred for every complete tile. The physical buffer
    # stride remains max_tile_stride_bytes so all four regions stay separate.
    var tile_bytes = max_rows_per_tile * row_bytes
    var tile_base = vtcm.alloc[UInt8](4 * max_tile_stride_bytes)

    var out_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var in_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = tile_base
    in_buf[0] = out_buf[0].unsafe_offset(max_tile_stride_bytes)
    out_buf[1] = in_buf[0].unsafe_offset(max_tile_stride_bytes)
    in_buf[1] = out_buf[1].unsafe_offset(max_tile_stride_bytes)

    # -----------------------------------------------------------------------
    # Load gamma and beta from DDR into VTCM once (DMA thread only).
    # All threads synchronize afterward so compute threads see the values.
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        var gamma_handle = DMAOps.submit_linear(
            thread_id,
            gamma_device_ddr.unsafe_bitcast[UInt8](),
            UInt32(parameter_bytes),
            gamma_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(gamma_handle)

        var beta_handle = DMAOps.submit_linear(
            thread_id,
            beta_device_ddr.unsafe_bitcast[UInt8](),
            UInt32(parameter_bytes),
            beta_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(beta_handle)

    sync_threads(thread_id)

    var num_tiles = ceildiv(rows_this_core, max_rows_per_tile)
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_tile_bytes = UInt32(last_tile_rows * row_bytes)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    # -----------------------------------------------------------------------
    # Stage 1: prime the pipeline by loading tile zero.
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        var first_bytes = UInt32(tile_bytes)
        if num_tiles == 1:
            first_bytes = last_tile_bytes

        src_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            input_ddr.unsafe_bitcast[UInt8](),
            first_bytes,
            in_buf[buf.curr],
            True,
            0,
        )

    # -----------------------------------------------------------------------
    # Stage 2: pipeline over non-tail tiles.
    #   prefetch tile+1 → barrier → compute tile → barrier → writeback tile
    # -----------------------------------------------------------------------
    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_bytes = UInt32(tile_bytes)
            if tile == num_tiles - 2:
                prefetch_bytes = last_tile_bytes

            src_dma_handle[buf.next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    (tile + 1) * tile_bytes
                ),
                prefetch_bytes,
                in_buf[buf.next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            # This is the global row represented by local row zero in the
            # current VTCM tile. It is required to select the correct absolute
            # gamma/beta channel range.
            var tile_start_row = start_row + tile * max_rows_per_tile

            _group_norm[dtype](
                out_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
                in_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
                gamma_vtcm,
                beta_vtcm,
                max_rows_per_tile,
                tile_start_row,
                num_groups,
                channels_per_group,
                spatial,
                epsilon,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr].unsafe_bitcast[UInt8](),
                UInt32(tile_bytes),
                output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    tile * tile_bytes
                ),
                True,
                0,
            )

            # Ensure the older writeback has finished before its physical
            # ping-pong region can be reused.
            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    # -----------------------------------------------------------------------
    # Stage 3: tail tile (or only tile when num_tiles == 1).
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        var tail_start_row = start_row + (num_tiles - 1) * max_rows_per_tile

        _group_norm[dtype](
            out_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
            in_buf[buf.curr].unsafe_bitcast[Scalar[dtype]](),
            gamma_vtcm,
            beta_vtcm,
            last_tile_rows,
            tail_start_row,
            num_groups,
            channels_per_group,
            spatial,
            epsilon,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        # order=1 ordering barrier ensures prior writebacks complete first.
        dst_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[buf.curr].unsafe_bitcast[UInt8](),
            last_tile_bytes,
            output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                (num_tiles - 1) * tile_bytes
            ),
            True,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _group_norm_streamed_pass1[
    dtype: DType,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
    chunk_elems: Int,
    thread_id: UInt32,
) -> Float32:
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return Float32(0)

    var elems_per_thread = ceildiv(chunk_elems, NUM_COMPUTE_THREADS)
    var thread_chunk_start = Int(thread_id) * elems_per_thread
    var thread_chunk_end = min(
        thread_chunk_start + elems_per_thread,
        chunk_elems,
    )
    var thread_chunk_elems = thread_chunk_end - thread_chunk_start

    if thread_chunk_elems <= 0:
        return Float32(0)

    var kernel = GroupNorm3Pass[dtype](
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )

    return kernel.pass1(
        input.unsafe_offset(thread_chunk_start),
        thread_chunk_elems,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _group_norm_streamed_pass2[
    dtype: DType,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
    chunk_elems: Int,
    mean: Float32,
    thread_id: UInt32,
) -> Float32:
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return Float32(0)

    var elems_per_thread = ceildiv(chunk_elems, NUM_COMPUTE_THREADS)
    var thread_chunk_start = Int(thread_id) * elems_per_thread
    var thread_chunk_end = min(
        thread_chunk_start + elems_per_thread,
        chunk_elems,
    )
    var thread_chunk_elems = thread_chunk_end - thread_chunk_start

    if thread_chunk_elems <= 0:
        return Float32(0)

    var kernel = GroupNorm3Pass[dtype](
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )

    return kernel.pass2(
        input.unsafe_offset(thread_chunk_start),
        thread_chunk_elems,
        mean,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _group_norm_streamed_pass3[
    dtype: DType,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
    global_row: Int,
    chunk_start: Int,
    chunk_elems: Int,
    mean: Float32,
    inv_std: Float32,
    thread_id: UInt32,
):
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var elems_per_thread = ceildiv(chunk_elems, NUM_COMPUTE_THREADS)
    var thread_chunk_start = Int(thread_id) * elems_per_thread
    var thread_chunk_end = min(
        thread_chunk_start + elems_per_thread,
        chunk_elems,
    )
    var thread_chunk_elems = thread_chunk_end - thread_chunk_start

    if thread_chunk_elems <= 0:
        return

    var kernel = GroupNorm3Pass[dtype](
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )

    kernel.pass3(
        output.unsafe_offset(thread_chunk_start),
        input.unsafe_offset(thread_chunk_start),
        gamma,
        beta,
        global_row,
        chunk_start + thread_chunk_start,
        thread_chunk_elems,
        mean,
        inv_std,
    )


@inline(.always)
def group_norm_streamed_impl[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var group_size = channels_per_group * spatial
    var num_channels = num_groups * channels_per_group
    var parameter_bytes = num_channels * elem_size

    # -----------------------------------------------------------------------
    # Partition complete GroupNorm rows across NSP cores.
    # -----------------------------------------------------------------------
    var remainder = num_rows % num_cores
    var rows_per_core = num_rows // num_cores

    var rows_this_core: Int
    var core_start_row: Int

    if core_id < remainder:
        rows_this_core = rows_per_core + 1
        core_start_row = core_id * (rows_per_core + 1)
    else:
        rows_this_core = rows_per_core
        core_start_row = (
            remainder * (rows_per_core + 1)
            + (core_id - remainder) * rows_per_core
        )

    if rows_this_core <= 0:
        return

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    # VTCM layout: [ full gamma | full beta | input chunk | output chunk ]
    var gamma_vtcm = vtcm.alloc(num_channels)
    var beta_vtcm = vtcm.alloc(num_channels)

    var vtcm_remaining_bytes = (
        vtcm.remaining() // 2 // Int(HVX_VECTOR_SIZE)
    ) * Int(HVX_VECTOR_SIZE)

    # region_bytes is the amount transferred/computed per iteration.
    var region_bytes = vtcm_remaining_bytes // 2
    var region_elems = region_bytes // elem_size

    assert region_bytes > 0, "group_norm: calculated VTCM region is empty"
    assert (
        region_elems > 0
    ), "group_norm: calculated VTCM region has no elements"

    var num_chunks = ceildiv(group_size, region_elems)

    var tile_base = vtcm.alloc[UInt8](2 * region_bytes)
    var in_buf = tile_base
    var out_buf = tile_base.unsafe_offset(region_bytes)

    # -----------------------------------------------------------------------
    # Load gamma and beta from DDR into VTCM once (DMA thread only).
    # All threads synchronize afterward so compute threads see the values.
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        var gamma_handle = DMAOps.submit_linear_copy(
            thread_id,
            gamma_device_ddr.unsafe_bitcast[UInt8](),
            parameter_bytes,
            gamma_vtcm.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(gamma_handle)

        var beta_handle = DMAOps.submit_linear_copy(
            thread_id,
            beta_device_ddr.unsafe_bitcast[UInt8](),
            parameter_bytes,
            beta_vtcm.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(beta_handle)

    sync_threads(thread_id)

    var reduction_scratch = out_buf.unsafe_bitcast[Float32]()

    # Only one row is active on a core at a time
    for local_row in range(rows_this_core):
        var global_row = core_start_row + local_row
        var row_start = global_row * group_size

        # ===================================================================
        # Mean sweep
        # ===================================================================
        var thread_row_sum = Float32(0)
        var mean_input_handle: UInt32 = 0

        for chunk in range(num_chunks):
            var chunk_start = chunk * region_elems
            var chunk_elems = min(
                region_elems,
                group_size - chunk_start,
            )

            if thread_id == DMA_THREAD:
                mean_input_handle = DMAOps.submit_linear_copy(
                    thread_id,
                    input_device_ddr.unsafe_offset(
                        row_start + chunk_start
                    ).unsafe_bitcast[UInt8](),
                    chunk_elems * elem_size,
                    in_buf,
                    0,
                )
                _ = DMAOps.wait(mean_input_handle)

            sync_threads(thread_id)

            thread_row_sum += _group_norm_streamed_pass1[dtype](
                in_buf.unsafe_bitcast[Scalar[dtype]](),
                num_groups,
                channels_per_group,
                spatial,
                epsilon,
                chunk_elems,
                thread_id,
            )

            sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            reduction_scratch.unsafe_offset(Int(thread_id))[] = thread_row_sum

        sync_threads(thread_id)

        if thread_id == 0:
            var total_row_sum = Float32(0)
            for i in range(NUM_COMPUTE_THREADS):
                total_row_sum += reduction_scratch.unsafe_offset(i)[]

            reduction_scratch.unsafe_offset(
                NUM_COMPUTE_THREADS
            )[] = total_row_sum / Float32(group_size)

        sync_threads(thread_id)

        var mean = Float32(0)
        if thread_id != DMA_THREAD:
            mean = reduction_scratch.unsafe_offset(NUM_COMPUTE_THREADS)[]

        sync_threads(thread_id)

        # ===================================================================
        # Variance sweep
        # ===================================================================
        var thread_row_squared_deviation_sum = Float32(0)
        var variance_input_handle: UInt32 = 0

        for chunk in range(num_chunks):
            var chunk_start = chunk * region_elems
            var chunk_elems = min(
                region_elems,
                group_size - chunk_start,
            )

            if thread_id == DMA_THREAD:
                variance_input_handle = DMAOps.submit_linear_copy(
                    thread_id,
                    input_device_ddr.unsafe_offset(
                        row_start + chunk_start
                    ).unsafe_bitcast[UInt8](),
                    chunk_elems * elem_size,
                    in_buf,
                    0,
                )
                _ = DMAOps.wait(variance_input_handle)

            sync_threads(thread_id)

            thread_row_squared_deviation_sum += _group_norm_streamed_pass2[
                dtype
            ](
                in_buf.unsafe_bitcast[Scalar[dtype]](),
                num_groups,
                channels_per_group,
                spatial,
                epsilon,
                chunk_elems,
                mean,
                thread_id,
            )

            sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            reduction_scratch.unsafe_offset(
                Int(thread_id)
            )[] = thread_row_squared_deviation_sum

        sync_threads(thread_id)

        if thread_id == 0:
            var row_squared_deviation_sum = Float32(0)
            for i in range(NUM_COMPUTE_THREADS):
                row_squared_deviation_sum += reduction_scratch.unsafe_offset(
                    i
                )[]

            var variance = row_squared_deviation_sum / Float32(group_size)
            reduction_scratch.unsafe_offset(NUM_COMPUTE_THREADS)[] = rsqrt(
                variance + epsilon
            )

        sync_threads(thread_id)

        var inv_std = Float32(0)
        if thread_id != DMA_THREAD:
            inv_std = reduction_scratch.unsafe_offset(NUM_COMPUTE_THREADS)[]

        sync_threads(thread_id)

        # ===================================================================
        # Affine sweep
        # ===================================================================
        var affine_input_handle: UInt32 = 0
        var affine_output_handle: UInt32 = 0

        for chunk in range(num_chunks):
            var chunk_start = chunk * region_elems
            var chunk_elems = min(
                region_elems,
                group_size - chunk_start,
            )
            var chunk_bytes = chunk_elems * elem_size

            if thread_id == DMA_THREAD:
                affine_input_handle = DMAOps.submit_linear_copy(
                    thread_id,
                    input_device_ddr.unsafe_offset(
                        row_start + chunk_start
                    ).unsafe_bitcast[UInt8](),
                    chunk_bytes,
                    in_buf,
                    0,
                )
                _ = DMAOps.wait(affine_input_handle)

            sync_threads(thread_id)

            _group_norm_streamed_pass3[dtype](
                out_buf.unsafe_bitcast[Scalar[dtype]](),
                in_buf.unsafe_bitcast[Scalar[dtype]](),
                gamma_vtcm,
                beta_vtcm,
                num_groups,
                channels_per_group,
                spatial,
                epsilon,
                global_row,
                chunk_start,
                chunk_elems,
                mean,
                inv_std,
                thread_id,
            )

            sync_threads(thread_id)

            if thread_id == DMA_THREAD:
                affine_output_handle = DMAOps.submit_linear_copy(
                    thread_id,
                    out_buf.unsafe_bitcast[UInt8](),
                    chunk_bytes,
                    output_device_ddr.unsafe_offset(
                        row_start + chunk_start
                    ).unsafe_bitcast[UInt8](),
                    1,
                )
                _ = DMAOps.wait(affine_output_handle)

            sync_threads(thread_id)


# ===--------------------------------------------------------------------------===
# Thin JIT-entry wrapper dispatched via compile_function / enqueue_function.
# ===--------------------------------------------------------------------------===


def group_norm_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
):
    group_norm_impl[dtype=dtype, num_cores](
        input_device_ddr,
        output_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )


def group_norm_streaming_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
):
    group_norm_streamed_impl[dtype=dtype, num_cores](
        input_device_ddr,
        output_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        num_groups,
        channels_per_group,
        spatial,
        epsilon,
    )


@inline(.always)
def group_norm_vtcm_region_bytes[
    dtype: DType,
](num_channels: Int,) -> Int:
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var gamma_end = num_channels * elem_size
    var beta_start = align_up(gamma_end, Int(HVX_VECTOR_SIZE))
    var beta_end = beta_start + num_channels * elem_size
    var data_start = align_up(beta_end, Int(HVX_VECTOR_SIZE))

    assert (
        data_start < DRAGONFLY_VTCM_BYTES
    ), "group_norm: gamma and beta exceed VTCM capacity"

    var remaining_bytes = DRAGONFLY_VTCM_BYTES - data_start

    return (remaining_bytes // 4 // Int(HVX_VECTOR_SIZE)) * Int(HVX_VECTOR_SIZE)


# ===--------------------------------------------------------------------------===
# Host-facing wrappers.
# ===--------------------------------------------------------------------------===


def group_norm[
    dtype: DType,
    //,
    num_cores: Int,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    num_groups: Int,
    channels_per_group: Int,
    spatial: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var num_channels = num_groups * channels_per_group
    var row_bytes = channels_per_group * spatial * elem_size
    var region_bytes = group_norm_vtcm_region_bytes[dtype](num_channels)

    if row_bytes > region_bytes:
        comptime streamed_func = group_norm_streaming_kernel[
            dtype=dtype,
            num_cores,
        ]
        var compiled = ctx.compile_function[streamed_func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            input,
            output,
            gamma,
            beta,
            num_rows,
            num_groups,
            channels_per_group,
            spatial,
            epsilon,
        )
    else:
        comptime complete_row_func = group_norm_kernel[
            dtype=dtype,
            num_cores,
        ]
        var compiled = ctx.compile_function[complete_row_func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            input,
            output,
            gamma,
            beta,
            num_rows,
            num_groups,
            channels_per_group,
            spatial,
            epsilon,
        )


# ===-----------------------------------------------------------------------===#
# `mo.reduce.group_norm` registration.
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.reduce.group_norm", DRAGONFLY)
struct GroupNorm:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        beta: Some[Input & Tensor],
        epsilon: Float32,
        num_groups: Int32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)
        comptime dtype = type_of(input).dtype
        comptime rank = type_of(input).rank
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(output).rank == rank
        comptime assert type_of(gamma).dtype == dtype
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).dtype == dtype
        comptime assert type_of(beta).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "reduce.group_norm: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            rank == 3 or rank == 4
        ), "reduce.group_norm on QAIC: only rank 3 or 4 supported"

        var input_tile = input.to_tile_tensor[dtype]()
        var output_tile = output.to_tile_tensor[dtype]()
        comptime for i in range(rank):
            if Int(output_tile.dim(i)) != Int(input_tile.dim(i)):
                raise Error("group_norm: input and output shapes differ")

        var n = Int(input_tile.dim(0))
        var channels = Int(input_tile.dim(1))
        var groups = Int(num_groups)

        if groups <= 0:
            raise Error("group_norm: num_groups must be positive")
        if channels % groups != 0:
            raise Error("group_norm: channels must be divisible by num_groups")
        if Int(gamma.shape()[0].value()) != channels:
            raise Error("group_norm: gamma length must equal channel count")
        if Int(beta.shape()[0].value()) != channels:
            raise Error("group_norm: beta length must equal channel count")

        # Everything past the channel axis is spatial, collapsed because the
        # reduction and the affine both treat it as one contiguous run.
        var spatial = 1
        for i in range(2, rank):
            spatial *= Int(input_tile.dim(i))

        var channels_per_group = channels // groups
        var num_rows = n * groups

        if num_rows == 0 or channels_per_group == 0 or spatial == 0:
            return

        group_norm[num_cores=DRAGONFLY_NUM_CORES](
            input_tile.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output_tile.as_unsafe_any_origin().unsafe_ptr(),
            gamma.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            beta.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            groups,
            channels_per_group,
            spatial,
            epsilon,
            ctx,
        )
