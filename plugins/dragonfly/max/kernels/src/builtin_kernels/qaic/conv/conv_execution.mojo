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
"""Tiled execution for FP16 implicit-GEMM Conv2D."""

from qaic_max.hmx import QAicHMXDims
from qaic_max.sync import sync_threads
from std.math import ceildiv

from ..matmul.matmul_universal_impl import _croutonize_b_tile_generic
from qaic_max.dma import DMAOps
from .conv_compute import (
    accumulate_product_tile,
    compute_product_tile,
    finalize_accumulator_tile,
    finalize_product_tile,
)
from .conv_dma import (
    prepare_input_tile,
    reorder_filter_tile,
    store_output_tile,
    submit_filter_tile,
)
from .conv_indices import Conv2DIndexMapper
from .conv_residual_dma import add_residual_bias_tile
from .conv_vtcm import Conv2DVtcm


@inline(.always)
def run_conv_tile[
    fuse_residual: Bool, has_bias: Bool
](
    input: Pointer[UInt8, MutUnsafeAnyOrigin],
    filter_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    residual: Pointer[UInt8, MutUnsafeAnyOrigin],
    bias: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    vtcm: Conv2DVtcm,
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    n_start: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Accumulates the complete K reduction for one output tile."""
    comptime assert (
        fuse_residual or not has_bias
    ), "bias fusion requires residual fusion"
    debug_assert(KC > 0, "KC must be positive")
    debug_assert(
        mapper.problem.gemm_k() > 0, "Conv2D reduction must be non-empty"
    )
    debug_assert(
        0 <= n_start < mapper.problem.gemm_n(),
        "N-tile start must be valid",
    )
    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    var channels_per_tile = KC // filter_area
    debug_assert(
        channels_per_tile > 0,
        "filter spatial extent must fit one channel in KC",
    )
    var num_k_tiles = ceildiv(mapper.problem.filter_channels, channels_per_tile)
    for k_tile in range(num_k_tiles):
        var channel_start = k_tile * channels_per_tile
        var channel_count = min(
            channels_per_tile,
            mapper.problem.filter_channels - channel_start,
        )
        prepare_input_tile(
            input,
            vtcm,
            mapper,
            group,
            m_start,
            channel_start,
            MC,
            KC,
            channels_per_tile,
            NC,
            thread_id,
            is_hmx,
        )
        if is_hmx:
            var handle = submit_filter_tile(
                filter_data,
                vtcm.Bc_raw,
                mapper,
                group,
                channel_start,
                n_start,
                KC,
                NC,
                channels_per_tile,
                thread_id,
                is_hmx,
            )
            _ = DMAOps.wait(handle)
        sync_threads(thread_id)

        var bc_wt_tile = QAicHMXDims(
            n_dim=Int32(1),
            x_dim=Int32(KC),
            y_dim=Int32(NC),
            d_dim=Int32(0),
            elem_size=Int32(0),
        )
        var raw_filter = vtcm.Bc_raw
        var b_crouton = vtcm.Bc_crouton
        if filter_area == 1:
            _croutonize_b_tile_generic[True](
                is_hmx,
                thread_id,
                raw_filter,
                vtcm.Bc_crouton,
                bc_wt_tile,
                channel_count,
                NC,
            )
        else:
            reorder_filter_tile(
                raw_filter,
                vtcm.Bc_crouton,
                vtcm.Cc_crouton,
                mapper,
                channel_start,
                channels_per_tile,
                n_start,
                KC,
                NC,
                thread_id,
            )
            sync_threads(thread_id)
            _croutonize_b_tile_generic[True](
                is_hmx,
                thread_id,
                vtcm.Bc_crouton,
                raw_filter,
                bc_wt_tile,
                KC,
                NC,
            )
            b_crouton = raw_filter
        sync_threads(thread_id)
        compute_product_tile(vtcm, b_crouton, is_hmx)
        sync_threads(thread_id)

        if num_k_tiles == 1:
            finalize_product_tile(vtcm, thread_id)
            comptime if fuse_residual:
                add_residual_bias_tile[has_bias](
                    residual,
                    bias,
                    vtcm.Cc_out,
                    vtcm.Cc_crouton,
                    vtcm.Bc_raw,
                    mapper,
                    group,
                    m_start,
                    n_start,
                    MC,
                    NC,
                    thread_id,
                    is_hmx,
                )
            store_output_tile(
                output,
                vtcm.Cc_out,
                mapper,
                group,
                m_start,
                n_start,
                MC,
                NC,
                thread_id,
                is_hmx,
            )
        else:
            accumulate_product_tile(
                vtcm,
                MC,
                NC,
                k_tile == 0,
                thread_id,
            )
            sync_threads(thread_id)

    if num_k_tiles > 1:
        finalize_accumulator_tile(vtcm, thread_id)
        comptime if fuse_residual:
            add_residual_bias_tile[has_bias](
                residual,
                bias,
                vtcm.Cc_crouton,
                vtcm.Cc_out,
                vtcm.Bc_raw,
                mapper,
                group,
                m_start,
                n_start,
                MC,
                NC,
                thread_id,
                is_hmx,
            )
        store_output_tile(
            output,
            vtcm.Cc_crouton,
            mapper,
            group,
            m_start,
            n_start,
            MC,
            NC,
            thread_id,
            is_hmx,
        )


@inline(.always)
def run_conv_tiles[
    fuse_residual: Bool, has_bias: Bool
](
    input: Pointer[UInt8, MutUnsafeAnyOrigin],
    filter_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    residual: Pointer[UInt8, MutUnsafeAnyOrigin],
    bias: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    vtcm: Conv2DVtcm,
    mapper: Conv2DIndexMapper,
    MC: Int,
    KC: Int,
    NC: Int,
    num_nsps: Int,
    nsp_id: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Runs this NSP's disjoint block of Conv2D output tiles."""
    comptime assert (
        fuse_residual or not has_bias
    ), "bias fusion requires residual fusion"
    debug_assert(num_nsps > 0, "number of NSPs must be positive")
    debug_assert(0 <= nsp_id < num_nsps, "NSP index must be in range")

    var num_m_tiles = ceildiv(mapper.problem.gemm_m(), MC)
    var num_n_tiles = ceildiv(mapper.problem.gemm_n(), NC)
    var tiles_per_group = num_m_tiles * num_n_tiles
    var total_tiles = mapper.problem.num_groups * tiles_per_group
    var tiles_per_nsp = ceildiv(total_tiles, num_nsps)
    var block_start = nsp_id * tiles_per_nsp
    var block_end = min(block_start + tiles_per_nsp, total_tiles)
    var tile = block_start
    while tile < block_end:
        var group, group_tile = divmod(tile, tiles_per_group)
        var m_tile, n_tile = divmod(group_tile, num_n_tiles)
        run_conv_tile[fuse_residual, has_bias](
            input,
            filter_data,
            residual,
            bias,
            output,
            vtcm,
            mapper,
            group,
            m_tile * MC,
            n_tile * NC,
            MC,
            KC,
            NC,
            thread_id,
            is_hmx,
        )
        tile += 1
