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

from qaic_std.qshim import (
    qshim_get_thread_id,
)

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.target import npu_core_idx, dma_thread_id, num_hvx_threads
from qaic_max.target import NPU_ALL_THREADS

from max.gpu.host import DeviceContext

from .softmax.exp import pred
from std.collections import Array
from std.math import ceildiv
from std.sys import (
    align_of,
    masked_load,
    masked_store,
    simd_width_of,
)


comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@inline(.always)
def _scale_and_apply_causal_mask[
    dtype: DType,
    batched: Bool = False,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    row_offset: Int,
    scale_value: Scalar[dtype],
    mask_value: Scalar[dtype],
    current_t: Int = 0,  # only used when batched=True
    q_len: Int = 0,  # only used when batched=True
):
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    var thread_id = UInt32(qshim_get_thread_id())
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var rows_per_thread = ceildiv(num_rows, Int(NUM_COMPUTE_THREADS))
    var start_row = Int(thread_id) * rows_per_thread
    if start_row >= num_rows:
        return

    var end_row = start_row + rows_per_thread
    if end_row > num_rows:
        end_row = num_rows

    var scale_vec = SIMD[dtype, width](scale_value)
    var mask_vec = SIMD[dtype, width](mask_value)

    for local_row in range(start_row, end_row):
        var global_row = row_offset + local_row
        var token_row = global_row
        comptime if batched:
            token_row = current_t + ((global_row - current_t) % q_len)

        var row_ptr_in = input.unsafe_offset(local_row * length)
        var row_ptr_out = output.unsafe_offset(local_row * length)

        # first_masked_col: keep columns [0, token_row], mask [token_row+1, length).
        var first_masked_col = token_row + 1
        if first_masked_col < 0:
            first_masked_col = 0
        elif first_masked_col > length:
            first_masked_col = length

        var keep_vec_elems = (first_masked_col // width) * width
        for col in range(0, keep_vec_elems, width):
            var vec = row_ptr_in.unsafe_load[width](col)
            row_ptr_out.unsafe_store[width](col, vec * scale_vec)

        var keep_tail = first_masked_col - keep_vec_elems
        if keep_tail > 0:
            var keep_mask = pred[width](keep_tail)
            var vec = masked_load[
                dtype=dtype,
                size=width,
                alignment=align_of[dtype](),
            ](
                addr=(row_ptr_in.unsafe_offset(keep_vec_elems)),
                mask=keep_mask,
                passthrough=SIMD[dtype, width](0),
            )
            masked_store[size=width, alignment=align_of[dtype]()](
                value=vec * scale_vec,
                addr=(row_ptr_out.unsafe_offset(keep_vec_elems)),
                mask=keep_mask,
            )

        var mask_len = length - first_masked_col
        if mask_len <= 0:
            continue

        var mask_vec_elems = (mask_len // width) * width
        for offset in range(0, mask_vec_elems, width):
            row_ptr_out.unsafe_store[width, alignment=align_of[dtype]()](
                first_masked_col + offset, mask_vec
            )

        var mask_tail = mask_len - mask_vec_elems
        if mask_tail > 0:
            var tail_start = first_masked_col + mask_vec_elems
            var tail_mask = pred[width](mask_tail)
            masked_store[size=width, alignment=align_of[dtype]()](
                value=mask_vec,
                addr=(row_ptr_out.unsafe_offset(tail_start)),
                mask=tail_mask,
            )


@inline(.always)
def scale_and_apply_causal_mask_impl[
    dtype: DType,
    //,
    num_cores: Int,
    batched: Bool = False,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    scale_value: Scalar[dtype],
    mask_value: Scalar[dtype],
    abs_row_start: Int = 0,
    q_len: Int = 0,
):
    """Fused scale + causal-mask across NSP cores."""
    var core_id = Int(npu_core_idx())

    var rows_per_core = ceildiv(num_rows, num_cores)
    var start_row = core_id * rows_per_core
    if start_row >= num_rows:
        return

    var rows_this_core = rows_per_core
    if start_row + rows_this_core > num_rows:
        rows_this_core = num_rows - start_row

    var input_ddr = input_device_ddr.unsafe_offset(start_row * length)
    var output_ddr = output_device_ddr.unsafe_offset(start_row * length)

    _scale_and_apply_causal_mask[dtype, batched](
        output_ddr,
        input_ddr,
        rows_this_core,
        length,
        abs_row_start + start_row,
        scale_value,
        mask_value,
        abs_row_start,
        q_len,
    )


def scale_and_apply_causal_mask_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    batched: Bool = False,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    scale_value: Scalar[dtype],
    mask_value: Scalar[dtype],
    abs_row_start: Int = 0,
    q_len: Int = 0,
):
    scale_and_apply_causal_mask_impl[dtype=dtype, num_cores, batched](
        input_device_ddr,
        output_device_ddr,
        num_rows,
        length,
        scale_value,
        mask_value,
        abs_row_start,
        q_len,
    )
