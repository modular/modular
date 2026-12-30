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
"""Residual and bias epilogue for the fused FP16 Conv2D kernel."""

from qaic_max.sync import sync_threads
from qaic_max.target import HVX_VECTOR_SIZE, num_hvx_threads
from std.math import iota
from std.sys import masked_load, masked_store

from qaic_max.dma import DMAOps
from .conv_indices import Conv2DIndexMapper


comptime _FP16_PER_HVX: Int = HVX_VECTOR_SIZE // 2
comptime _NUM_HVX: Int = num_hvx_threads()


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _add_residual_bias_tile_hvx[
    has_bias: Bool
](
    dst: MutPointer[UInt8, _],
    residual_scratch: ImmPointer[UInt8, _],
    bias_scratch: ImmPointer[UInt8, _],
    m_count: Int,
    n_count: Int,
    NC: Int,
    thread_id: UInt32,
):
    var dst_fp16 = dst.unsafe_bitcast[Float16]()
    var residual_fp16 = residual_scratch.unsafe_bitcast[Float16]()
    var bias_fp16 = bias_scratch.unsafe_bitcast[Float16]()
    var lanes = iota[DType.int32, _FP16_PER_HVX]()
    var zero = SIMD[DType.float16, _FP16_PER_HVX](0)

    for row in range(Int(thread_id), m_count, _NUM_HVX):
        var row_offset = row * NC
        for col in range(0, n_count, _FP16_PER_HVX):
            var count = min(_FP16_PER_HVX, n_count - col)
            var mask = lanes.lt(Int32(count))
            var output_chunk = masked_load[
                dtype=DType.float16,
                size=_FP16_PER_HVX,
                alignment=2,
            ](
                addr=dst_fp16.unsafe_offset(row_offset + col),
                mask=mask,
                passthrough=zero,
            )
            var residual_chunk = masked_load[
                dtype=DType.float16,
                size=_FP16_PER_HVX,
                alignment=2,
            ](
                addr=residual_fp16.unsafe_offset(row_offset + col),
                mask=mask,
                passthrough=zero,
            )
            var result = output_chunk + residual_chunk
            comptime if has_bias:
                var bias_chunk = masked_load[
                    dtype=DType.float16,
                    size=_FP16_PER_HVX,
                    alignment=2,
                ](
                    addr=bias_fp16.unsafe_offset(col),
                    mask=mask,
                    passthrough=zero,
                )
                result += bias_chunk
            masked_store[size=_FP16_PER_HVX, alignment=2](
                value=result,
                addr=dst_fp16.unsafe_offset(row_offset + col),
                mask=mask,
            )


@inline(.always)
def add_residual_bias_tile[
    has_bias: Bool
](
    residual: ImmPointer[UInt8, _],
    bias: ImmPointer[UInt8, _],
    dst: MutPointer[UInt8, _],
    residual_scratch: MutPointer[UInt8, _],
    bias_scratch: MutPointer[UInt8, _],
    mapper: Conv2DIndexMapper,
    group: Int,
    m_start: Int,
    n_start: Int,
    MC: Int,
    NC: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Adds one matching NHWC residual tile and channel bias with HVX."""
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
        var residual_handle = DMAOps.submit_2d(
            thread_id,
            residual.unsafe_offset(output_index * 2),
            residual_scratch,
            UInt32(m_count),
            UInt32(n_count * 2),
            UInt32(NC * 2),
            UInt32(mapper.problem.output_channels * 2),
            0,
        )
        _ = DMAOps.wait(residual_handle)

        comptime if has_bias:
            var bias_handle = DMAOps.submit_linear_copy(
                thread_id,
                bias.unsafe_offset(output_channel * 2),
                n_count * 2,
                bias_scratch,
                0,
            )
            _ = DMAOps.wait(bias_handle)
    sync_threads(thread_id)

    if thread_id < UInt32(_NUM_HVX):
        _add_residual_bias_tile_hvx[has_bias](
            dst,
            residual_scratch,
            bias_scratch,
            m_count,
            n_count,
            NC,
            thread_id,
        )
    sync_threads(thread_id)
