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
"""Device-side execution entry for FP16 NHWC Conv2D."""

from max.gpu.host import DeviceContext, Dim
from qaic_std.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.target import NPU_ALL_THREADS

from ..utils import DRAGONFLY_NUM_CORES
from .conv_execution import run_conv_tiles
from .conv_indices import Conv2DIndexMapper
from .conv_problem import Conv2DProblemShape
from .conv_tiling import select_conv2d_tiles
from .conv_vtcm import Conv2DVtcm


@inline(.never)
def conv2d_fp16_impl[
    num_nsps: Int
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    input_data: Pointer[Float16, MutUnsafeAnyOrigin],
    filter_data: Pointer[Float16, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
):
    """Executes one FP16 NHWC/FCRS Conv2D across `num_nsps` NSPs."""
    comptime assert num_nsps > 0, "Conv2D requires at least one NSP"
    debug_assert(mapper.problem.num_groups > 0, "num_groups must be positive")
    debug_assert(
        mapper.problem.input_channels
        == mapper.problem.filter_channels * mapper.problem.num_groups,
        "FCRS channels must match NHWC channels per group",
    )
    debug_assert(
        mapper.problem.output_channels % mapper.problem.num_groups == 0,
        "output channels must be divisible by num_groups",
    )

    var nsp_id = Int(npu_core_idx())
    var effective_num_nsps = min(num_nsps, Int(npu_num_cores()))
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    var config = select_conv2d_tiles(mapper.problem, effective_num_nsps)
    var vtcm = Conv2DVtcm(config.MC, config.KC, config.NC)
    run_conv_tiles[False, False](
        input_data.unsafe_bitcast[UInt8](),
        filter_data.unsafe_bitcast[UInt8](),
        output.unsafe_bitcast[UInt8](),
        output.unsafe_bitcast[UInt8](),
        output.unsafe_bitcast[UInt8](),
        vtcm,
        mapper,
        config.MC,
        config.KC,
        config.NC,
        effective_num_nsps,
        nsp_id,
        thread_id,
        is_hmx,
    )


def conv2d_fp16(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    input_data: Pointer[Float16, MutUnsafeAnyOrigin],
    filter_data: Pointer[Float16, MutUnsafeAnyOrigin],
    batch: Int,
    input_height: Int,
    input_width: Int,
    input_channels: Int,
    filter_height: Int,
    filter_width: Int,
    filter_channels: Int,
    output_height: Int,
    output_width: Int,
    output_channels: Int,
    num_groups: Int,
    stride_height: Int,
    stride_width: Int,
    dilation_height: Int,
    dilation_width: Int,
    padding_top: Int,
    padding_left: Int,
    ctx: DeviceContext,
) raises:
    """Compiles and enqueues one FP16 NHWC/FCRS Conv2D dispatch."""

    @__allow_legacy_any_origin_fields
    def kernel() {
        var output,
        var input_data,
        var filter_data,
        var batch,
        var input_height,
        var input_width,
        var input_channels,
        var filter_height,
        var filter_width,
        var filter_channels,
        var output_height,
        var output_width,
        var output_channels,
        var num_groups,
        var stride_height,
        var stride_width,
        var dilation_height,
        var dilation_width,
        var padding_top,
        var padding_left,
    }:
        var problem = Conv2DProblemShape(
            batch=batch,
            input_height=input_height,
            input_width=input_width,
            input_channels=input_channels,
            filter_height=filter_height,
            filter_width=filter_width,
            filter_channels=filter_channels,
            output_height=output_height,
            output_width=output_width,
            output_channels=output_channels,
            num_groups=num_groups,
        )
        var mapper = Conv2DIndexMapper(
            problem=problem^,
            stride_height=stride_height,
            stride_width=stride_width,
            dilation_height=dilation_height,
            dilation_width=dilation_width,
            padding_top=padding_top,
            padding_left=padding_left,
        )
        conv2d_fp16_impl[DRAGONFLY_NUM_CORES](
            output,
            input_data,
            filter_data,
            mapper,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kernel)](),
        kernel,
        grid_dim=Dim(DRAGONFLY_NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
