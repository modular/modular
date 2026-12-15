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
"""Device-side entry for fused FP16 Conv2D and residual addition."""

from max.gpu.host import DeviceContext, Dim
from qaic_std.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.target import NPU_ALL_THREADS

from ..utils import DRAGONFLY_NUM_CORES
from .conv_indices import Conv2DIndexMapper
from .conv_problem import Conv2DProblemShape
from .conv_execution import run_conv_tiles
from .conv_tiling import select_conv2d_tiles
from .conv_vtcm import Conv2DVtcm


@inline(.never)
def conv2d_residual_add_fp16_impl[
    num_nsps: Int, has_bias: Bool
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    input_data: Pointer[Float16, MutUnsafeAnyOrigin],
    filter_data: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float16, MutUnsafeAnyOrigin],
    mapper: Conv2DIndexMapper,
):
    """Executes fused FP16 Conv2D, residual add, and optional bias."""
    comptime assert num_nsps > 0, "Conv2D requires at least one NSP"
    debug_assert(
        mapper.problem.num_groups == 1, "fused Conv2D requires group 1"
    )

    var nsp_id = Int(npu_core_idx())
    var effective_num_nsps = min(num_nsps, Int(npu_num_cores()))
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    var config = select_conv2d_tiles(mapper.problem, effective_num_nsps)
    var vtcm = Conv2DVtcm(config.MC, config.KC, config.NC)
    run_conv_tiles[True, has_bias](
        input_data.unsafe_bitcast[UInt8](),
        filter_data.unsafe_bitcast[UInt8](),
        residual.unsafe_bitcast[UInt8](),
        bias.unsafe_bitcast[UInt8](),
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


def conv2d_residual_add_fp16[
    has_bias: Bool
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    input_data: Pointer[Float16, MutUnsafeAnyOrigin],
    filter_data: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float16, MutUnsafeAnyOrigin],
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
    stride_height: Int,
    stride_width: Int,
    padding_top: Int,
    padding_left: Int,
    ctx: DeviceContext,
) raises:
    """Compiles and enqueues fused FP16 Conv2D and residual addition."""

    @__allow_legacy_any_origin_fields
    def kernel() {
        var output,
        var input_data,
        var filter_data,
        var residual,
        var bias,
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
        var stride_height,
        var stride_width,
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
            num_groups=1,
        )
        var mapper = Conv2DIndexMapper(
            problem=problem^,
            stride_height=stride_height,
            stride_width=stride_width,
            dilation_height=1,
            dilation_width=1,
            padding_top=padding_top,
            padding_left=padding_left,
        )
        conv2d_residual_add_fp16_impl[DRAGONFLY_NUM_CORES, has_bias](
            output,
            input_data,
            filter_data,
            residual,
            bias,
            mapper,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kernel)](),
        kernel,
        grid_dim=Dim(DRAGONFLY_NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
