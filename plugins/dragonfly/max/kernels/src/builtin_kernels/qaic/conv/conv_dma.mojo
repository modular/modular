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
"""UDMA staging for FP16 implicit-GEMM Conv2D operands."""

from qaic_max.hmx import (
    hmx_flat_dims_yd,
)
from ..tile.hmx_crouton import (
    hmx_rm_matmul_lhs_to_crouton_16b,
)
from qaic_max.sync import sync_threads
from qaic_max.target import HVX_VECTOR_SIZE, num_hvx_threads
from std.math import iota
from std.sys import masked_load, masked_store
from std.sys.intrinsics import llvm_intrinsic

from qaic_max.dma import DMAOps
from .conv_indices import Conv2DIndexMapper
from .conv_vtcm import Conv2DVtcm


comptime _FP16_PER_HVX: Int = HVX_VECTOR_SIZE // 2
comptime _NUM_HVX: Int = num_hvx_threads()
comptime _NUM_CROUTON_HVX: Int = min(_NUM_HVX, 4)
comptime _CROUTON_REPLICATION: Int = _NUM_HVX // _NUM_CROUTON_HVX


@inline(.always)
def _vgather_fp16(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    max_index_bytes: Int,
    offsets: SIMD[DType.int32, _FP16_PER_HVX],
):
    llvm_intrinsic[
        "llvm.hexagon.V6.vgathermhw.128B", NoneType, has_side_effect=True
    ](dst, Int32(Int(src)), Int32(max_index_bytes), offsets)


@inline(.never)
def _zero_fp16_tile(
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    num_elements: Int,
    thread_id: UInt32,
):
    var zero = SIMD[.float16, _FP16_PER_HVX](0)
    var dst_fp16 = dst.unsafe_bitcast[Float16]()
    for offset in range(
        Int(thread_id) * _FP16_PER_HVX,
        num_elements,
        _NUM_HVX * _FP16_PER_HVX,
    ):
        dst_fp16.unsafe_offset(offset).unsafe_store[alignment=HVX_VECTOR_SIZE](
            zero
        )


@inline(.always)
def _input_region_run_length(
    mapper: Conv2DIndexMapper,
    group: Int,
    m: Int,
    m_end: Int,
    k: Int,
) -> Int:
    if not mapper.is_input_in_bounds(group, m, k):
        return 0
    var batch, input_height, input_width, _ = mapper.input_coordinate(
        group, m, k
    )
    var run = 1
    while m + run < m_end:
        if not mapper.is_input_in_bounds(group, m + run, k):
            break
        var next_batch, next_height, next_width, _ = mapper.input_coordinate(
            group, m + run, k
        )
        if (
            next_batch != batch
            or next_height != input_height
            or next_width != input_width + run * mapper.stride_width
        ):
            break
        run += 1
    return run


@inline(.always)
def _count_input_channel_regions(
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    channel_start: Int,
    MC: Int,
    channels_per_tile: Int,
) -> Int:
    var m_end = min(m_start + MC, mapper.problem.gemm_m())
    var channel_end = min(
        channel_start + channels_per_tile, mapper.problem.filter_channels
    )
    if channel_end <= channel_start:
        return 0

    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    var regions = 0
    for tap in range(filter_area):
        var k = tap * mapper.problem.filter_channels + channel_start
        var m = m_start
        while m < m_end:
            var run = _input_region_run_length(mapper, group, m, m_end, k)
            if run == 0:
                m += 1
            else:
                regions += 1
                m += run
    return regions


@inline(.always)
def stage_input_tile(
    input: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    channel_start: Int,
    MC: Int,
    KC: Int,
    channels_per_tile: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Stages one zero-padded FP16 implicit-GEMM A tile into raw VTCM."""
    debug_assert(
        mapper.problem.input_channels
        == mapper.problem.filter_channels * mapper.problem.num_groups,
        "FCRS channels must match NHWC channels per group",
    )
    debug_assert(MC % 32 == 0 and KC % 32 == 0, "MC and KC must be HMX aligned")
    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    debug_assert(filter_area > 0, "filter area must be positive")
    debug_assert(
        channels_per_tile > 0 and filter_area * channels_per_tile <= KC,
        "channel-block K tile must fit KC",
    )

    if thread_id < UInt32(_NUM_HVX):
        _zero_fp16_tile(dst, MC * KC, thread_id)
    sync_threads(thread_id)

    var region_count = 0
    if is_hmx:
        region_count = _count_input_channel_regions(
            mapper,
            group,
            m_start,
            channel_start,
            MC,
            channels_per_tile,
        )
    sync_threads(thread_id)

    if is_hmx:
        var regions_remaining = region_count
        var handle: UInt32 = 0
        var m_end = min(m_start + MC, mapper.problem.gemm_m())
        var channel_end = min(
            channel_start + channels_per_tile,
            mapper.problem.filter_channels,
        )
        var channels = channel_end - channel_start

        for tap in range(filter_area):
            var k = tap * mapper.problem.filter_channels + channel_start
            var local_k = tap * channels_per_tile
            var m = m_start

            while m < m_end:
                var run = _input_region_run_length(mapper, group, m, m_end, k)
                if run == 0:
                    m += 1
                    continue

                var batch, input_height, input_width, input_channel = (
                    mapper.input_coordinate(group, m, k)
                )
                var input_index = (
                    (batch * mapper.problem.input_height + input_height)
                    * mapper.problem.input_width
                    + input_width
                ) * mapper.problem.input_channels + input_channel
                regions_remaining -= 1
                handle = DMAOps.submit_2d_region(
                    thread_id,
                    input.unsafe_offset(input_index * 2),
                    dst.unsafe_offset(((m - m_start) * KC + local_k) * 2),
                    UInt32(run),
                    UInt32(channels * 2),
                    UInt32(KC * 2),
                    UInt32(
                        mapper.stride_width * mapper.problem.input_channels * 2
                    ),
                    regions_remaining == 0,
                    region_count > 1,
                    0,
                )
                m += run

        if region_count > 0:
            _ = DMAOps.wait(handle)
    sync_threads(thread_id)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _pack_input_slab(
    slab: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
    m_start: Int,
    slab_row_start: Int,
    MC: Int,
    KC: Int,
    channels_per_tile: Int,
    channel_count: Int,
    thread_id: UInt32,
):
    if thread_id >= UInt32(_NUM_HVX):
        return

    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    var m_count = min(MC, mapper.problem.gemm_m() - m_start)
    var used_k = filter_area * channels_per_tile
    var slab_fp16 = slab.unsafe_bitcast[Float16]()
    var dst_fp16 = dst.unsafe_bitcast[Float16]()
    var lanes = iota[DType.int32, _FP16_PER_HVX]()
    var zero = SIMD[DType.float16, _FP16_PER_HVX](0)
    var use_aligned_vectors = (
        KC % _FP16_PER_HVX == 0
        and channels_per_tile % _FP16_PER_HVX == 0
        and channel_count % _FP16_PER_HVX == 0
    )
    var output_spatial = (
        mapper.problem.output_height * mapper.problem.output_width
    )

    for local_m in range(Int(thread_id), MC, _NUM_HVX):
        var dst_row = dst_fp16.unsafe_offset(local_m * KC)
        var valid_m = local_m < m_count
        var output_height = 0
        var output_width = 0
        if valid_m:
            var _, spatial_index = divmod(m_start + local_m, output_spatial)
            output_height, output_width = divmod(
                spatial_index, mapper.problem.output_width
            )

        var tap = 0
        for filter_row in range(mapper.problem.filter_height):
            var input_height = (
                output_height * mapper.stride_height
                - mapper.padding_top
                + filter_row * mapper.dilation_height
            )
            for filter_col in range(mapper.problem.filter_width):
                var input_width = (
                    output_width * mapper.stride_width
                    - mapper.padding_left
                    + filter_col * mapper.dilation_width
                )
                var in_bounds = (
                    valid_m
                    and 0 <= input_height < mapper.problem.input_height
                    and 0 <= input_width < mapper.problem.input_width
                )
                var slab_pixel = 0
                if in_bounds:
                    slab_pixel = (
                        input_height - slab_row_start
                    ) * mapper.problem.input_width + input_width

                var dst_tap = dst_row.unsafe_offset(tap * channels_per_tile)
                for channel in range(0, channels_per_tile, _FP16_PER_HVX):
                    var block_count = min(
                        _FP16_PER_HVX, channels_per_tile - channel
                    )
                    var valid_count = 0
                    if in_bounds:
                        valid_count = min(block_count, channel_count - channel)
                        if valid_count < 0:
                            valid_count = 0

                    var values = zero
                    if valid_count == _FP16_PER_HVX and use_aligned_vectors:
                        values = slab_fp16.unsafe_offset(
                            slab_pixel * channel_count + channel
                        ).unsafe_load[
                            width=_FP16_PER_HVX,
                            alignment=HVX_VECTOR_SIZE,
                        ]()
                    elif valid_count == _FP16_PER_HVX:
                        values = slab_fp16.unsafe_offset(
                            slab_pixel * channel_count + channel
                        ).unsafe_load[width=_FP16_PER_HVX, alignment=2]()
                    elif valid_count > 0:
                        values = masked_load[
                            dtype=DType.float16,
                            size=_FP16_PER_HVX,
                            alignment=2,
                        ](
                            addr=slab_fp16.unsafe_offset(
                                slab_pixel * channel_count + channel
                            ),
                            mask=lanes.lt(Int32(valid_count)),
                            passthrough=zero,
                        )

                    var dst_block = dst_tap.unsafe_offset(channel)
                    if use_aligned_vectors:
                        dst_block.unsafe_store[
                            width=_FP16_PER_HVX,
                            alignment=HVX_VECTOR_SIZE,
                        ](values)
                    else:
                        masked_store[size=_FP16_PER_HVX, alignment=2](
                            value=values,
                            addr=dst_block,
                            mask=lanes.lt(Int32(block_count)),
                        )
                tap += 1

        for k in range(used_k, KC, _FP16_PER_HVX):
            var count = min(_FP16_PER_HVX, KC - k)
            masked_store[size=_FP16_PER_HVX, alignment=2](
                value=zero,
                addr=dst_row.unsafe_offset(k),
                mask=lanes.lt(Int32(count)),
            )


@inline(.always)
def _can_stage_input_slab(
    mapper: Conv2DIndexMapper,
    m_start: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    channel_count: Int,
) -> Tuple[Bool, Int, Int]:
    var m_count = min(MC, mapper.problem.gemm_m() - m_start)
    if m_count <= 0 or channel_count <= 0:
        return (False, 0, 0)

    var spatial = mapper.problem.output_height * mapper.problem.output_width
    var first_batch, first_spatial = divmod(m_start, spatial)
    var first_height, _ = divmod(first_spatial, mapper.problem.output_width)
    var last_batch, last_spatial = divmod(m_start + m_count - 1, spatial)
    var last_height, _ = divmod(last_spatial, mapper.problem.output_width)
    if first_batch != last_batch:
        return (False, 0, 0)

    var first_input_col = -mapper.padding_left
    var last_input_col = (
        (mapper.problem.output_width - 1) * mapper.stride_width
        - mapper.padding_left
        + (mapper.problem.filter_width - 1) * mapper.dilation_width
    )
    if first_input_col > 0 or last_input_col < mapper.problem.input_width - 1:
        return (False, 0, 0)

    var first_input_row = max(
        0, first_height * mapper.stride_height - mapper.padding_top
    )
    var last_input_row = min(
        mapper.problem.input_height - 1,
        last_height * mapper.stride_height
        - mapper.padding_top
        + (mapper.problem.filter_height - 1) * mapper.dilation_height,
    )
    var slab_rows = last_input_row - first_input_row + 1
    if slab_rows <= 0:
        return (False, 0, 0)
    var slab_elements = slab_rows * mapper.problem.input_width * channel_count
    return (slab_elements <= KC * NC, first_input_row, slab_rows)


@inline(.always)
def _croutonize_input_tile(
    vtcm: Conv2DVtcm,
    MC: Int,
    KC: Int,
    thread_id: UInt32,
):
    """Converts one complete row-major A tile into HMX crouton layout."""
    if thread_id < UInt32(_NUM_CROUTON_HVX):
        var ac_flat = hmx_flat_dims_yd(MC, KC)
        var ac_crouton = vtcm.dims.lhs_crouton
        comptime for rep in range(_CROUTON_REPLICATION):
            var converter_thread = Int32(
                Int(thread_id) + rep * _NUM_CROUTON_HVX
            )
            _ = hmx_rm_matmul_lhs_to_crouton_16b(
                vtcm.Ac_crouton,
                vtcm.Ac_raw,
                Pointer(to=ac_crouton).unsafe_bitcast[UInt8](),
                Pointer(to=ac_flat).unsafe_bitcast[UInt8](),
                converter_thread,
            )


@inline(.always)
def prepare_input_tile(
    input: Pointer[UInt8, MutUnsafeAnyOrigin],
    vtcm: Conv2DVtcm,
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    channel_start: Int,
    MC: Int,
    KC: Int,
    channels_per_tile: Int,
    NC: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Stages and croutonizes one FP16 implicit-GEMM A tile."""
    var channel_count = min(
        channels_per_tile, mapper.problem.filter_channels - channel_start
    )
    var use_slab, slab_row_start, slab_rows = _can_stage_input_slab(
        mapper, m_start, MC, KC, NC, channel_count
    )
    if use_slab:
        var slab = vtcm.Bc_raw
        if is_hmx:
            var m_spatial = (
                mapper.problem.output_height * mapper.problem.output_width
            )
            var batch, _ = divmod(m_start, m_spatial)
            var input_index = (
                (batch * mapper.problem.input_height + slab_row_start)
                * mapper.problem.input_width
                * mapper.problem.input_channels
                + group * mapper.problem.filter_channels
                + channel_start
            )
            var handle = DMAOps.submit_2d_region(
                thread_id,
                input.unsafe_offset(input_index * 2),
                slab,
                UInt32(slab_rows * mapper.problem.input_width),
                UInt32(channel_count * 2),
                UInt32(channel_count * 2),
                UInt32(mapper.problem.input_channels * 2),
                True,
                False,
                0,
            )
            _ = DMAOps.wait(handle)
        sync_threads(thread_id)
        _pack_input_slab(
            slab,
            vtcm.Ac_raw,
            mapper,
            m_start,
            slab_row_start,
            MC,
            KC,
            channels_per_tile,
            channel_count,
            thread_id,
        )
        sync_threads(thread_id)
    else:
        stage_input_tile(
            input,
            vtcm.Ac_raw,
            mapper,
            group,
            m_start,
            channel_start,
            MC,
            KC,
            channels_per_tile,
            thread_id,
            is_hmx,
        )
    _croutonize_input_tile(vtcm, MC, KC, thread_id)
    sync_threads(thread_id)


@inline(.always)
def submit_filter_tile(
    filter_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
    group: Int,
    channel_start: Int,
    n_start: Int,
    KC: Int,
    NC: Int,
    channels_per_tile: Int,
    thread_id: UInt32,
    is_hmx: Bool,
) -> UInt32:
    """Submits one FP16 FCRS filter tile DMA without waiting."""
    debug_assert(
        channel_start >= 0 and n_start >= 0,
        "tile starts must be non-negative",
    )
    debug_assert(
        KC > 0 and NC > 0 and KC % 32 == 0 and NC % 32 == 0,
        "KC and NC must be positive and HMX aligned",
    )
    if not is_hmx:
        return 0

    var channel_end = min(
        channel_start + channels_per_tile, mapper.problem.filter_channels
    )
    var n_end = min(n_start + NC, mapper.problem.gemm_n())
    var n_count = n_end - n_start
    var channel_count = channel_end - channel_start
    if n_count <= 0 or channel_count <= 0:
        return 0

    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    debug_assert(
        filter_area * channels_per_tile <= KC,
        "native FCRS channel tile must fit KC",
    )
    var filter_stride = mapper.problem.filter_channels * filter_area
    var output_channel = group * mapper.problem.gemm_n() + n_start
    var filter_index = (
        output_channel * filter_stride + channel_start * filter_area
    )
    return DMAOps.submit_2d_region(
        thread_id,
        filter_data.unsafe_offset(filter_index * 2),
        dst,
        UInt32(n_count),
        UInt32(channel_count * filter_area * 2),
        UInt32(KC * 2),
        UInt32(filter_stride * 2),
        True,
        False,
        0,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def reorder_filter_tile(
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    scratch_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
    channel_start: Int,
    channels_per_tile: Int,
    n_start: Int,
    KC: Int,
    NC: Int,
    thread_id: UInt32,
):
    """Reorders native FCRS channel tiles into transposed-RHS `[N, K]`."""
    if thread_id >= UInt32(_NUM_HVX):
        return

    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    var channel_count = min(
        channels_per_tile, mapper.problem.filter_channels - channel_start
    )
    var n_count = min(NC, mapper.problem.gemm_n() - n_start)
    if channel_count <= 0 or n_count <= 0:
        return

    var src_fp16 = src.unsafe_bitcast[Float16]()
    var dst_fp16 = dst.unsafe_bitcast[Float16]()
    var scratch = scratch_base.unsafe_offset(
        Int(thread_id) * HVX_VECTOR_SIZE
    ).unsafe_bitcast[Float16]()
    var lanes = iota[DType.int32, _FP16_PER_HVX]()
    # `vgathermhw` consumes a vector pair: its low vector supplies offsets for
    # even halfwords and its high vector supplies offsets for odd halfwords.
    var gather_channels = ((lanes & Int32(31)) << Int32(1)) | (
        lanes >> Int32(5)
    )
    var offsets = gather_channels * Int32(filter_area * 2)
    var zero = SIMD[DType.float16, _FP16_PER_HVX](0)
    var zero_offsets = SIMD[DType.int32, _FP16_PER_HVX](0)
    var used_k = filter_area * channels_per_tile

    for n in range(Int(thread_id), n_count, _NUM_HVX):
        var src_row = src_fp16.unsafe_offset(n * KC)
        var dst_row = dst_fp16.unsafe_offset(n * KC)
        for tap in range(filter_area):
            for channel in range(0, channels_per_tile, _FP16_PER_HVX):
                var block_count = min(
                    _FP16_PER_HVX, channels_per_tile - channel
                )
                var valid_count = min(block_count, channel_count - channel)
                if valid_count < 0:
                    valid_count = 0

                var gathered = zero
                if valid_count > 0:
                    var active_offsets = offsets
                    if valid_count < _FP16_PER_HVX:
                        active_offsets = gather_channels.lt(
                            Int32(valid_count)
                        ).select(offsets, zero_offsets)
                    _vgather_fp16(
                        scratch,
                        src_row.unsafe_offset(channel * filter_area + tap),
                        ((filter_area * (valid_count - 1)) + 1) * 2,
                        active_offsets,
                    )
                    gathered = scratch.unsafe_load[
                        width=_FP16_PER_HVX, alignment=HVX_VECTOR_SIZE
                    ]()
                    if valid_count < _FP16_PER_HVX:
                        gathered = lanes.lt(Int32(valid_count)).select(
                            gathered, zero
                        )
                masked_store[size=_FP16_PER_HVX, alignment=2](
                    value=gathered,
                    addr=dst_row.unsafe_offset(
                        tap * channels_per_tile + channel
                    ),
                    mask=lanes.lt(Int32(block_count)),
                )

        for k in range(used_k, KC, _FP16_PER_HVX):
            var count = min(_FP16_PER_HVX, KC - k)
            masked_store[size=_FP16_PER_HVX, alignment=2](
                value=zero,
                addr=dst_row.unsafe_offset(k),
                mask=lanes.lt(Int32(count)),
            )


@inline(.always)
def store_output_tile(
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    n_start: Int,
    MC: Int,
    NC: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Stores one row-major FP16 C tile into its valid NHWC output region."""
    debug_assert(
        m_start >= 0 and n_start >= 0, "tile starts must be non-negative"
    )

    var m_count = min(MC, mapper.problem.gemm_m() - m_start)
    var n_count = min(NC, mapper.problem.gemm_n() - n_start)
    if m_count < 0:
        m_count = 0
    if n_count < 0:
        n_count = 0

    if is_hmx and m_count > 0 and n_count > 0:
        var batch, output_height, output_width, output_channel = (
            mapper.output_coordinate(group, m_start, n_start)
        )
        var output_index = (
            (batch * mapper.problem.output_height + output_height)
            * mapper.problem.output_width
            + output_width
        ) * mapper.problem.output_channels + output_channel
        var handle = DMAOps.submit_2d(
            thread_id,
            src,
            output.unsafe_offset(output_index * 2),
            UInt32(m_count),
            UInt32(n_count * 2),
            UInt32(mapper.problem.output_channels * 2),
            UInt32(NC * 2),
            0,
        )
        _ = DMAOps.wait(handle)
    sync_threads(thread_id)
