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
"""Dragonfly `mo.split` registration — the dual of `mo.concat`.

Split is pure data movement: output `i` (axis size `o_i`) is one strided 2D copy
out of the input along `axis`:

    inner  = product of dims after axis (contiguous trailing block)
    outer  = product of dims before axis (number of slabs / rows)
    height = outer
    row    = o_i * inner * sizeof(dtype)   (== dst row stride; output is dense)
    src row stride = in_axis * inner * sizeof(dtype)   (in_axis = Sum o_i)
    src base byte offset = (prefix sum of o_i) * inner * sizeof(dtype)

Where `mo.concat` reads dense inputs and writes a strided output, `mo.split`
reads a strided input and writes dense outputs — the per-slab DMA is the same,
just src<->dst reversed. The whole split is one kernel dispatch: the `outer`
rows are partitioned across the NSP cores, and each core issues one
`DMAOps.submit_2d` per output for its row slice. For `axis == 0` `outer` is 1, so
it degenerates to one contiguous copy per output on a single core.

`mo.split` also carries a `split_sizes` operand, but the per-output sizes are
already encoded in the result tensor shapes (`output[i].dim_size(axis)`), so the
buffer is accepted to match the op signature and otherwise unused — mirroring the
generic `mo.split` kernel.
"""

import extensibility
from std.collections import Array
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import size_of
from extensibility import Input, Output, Tensor, TensorTuple, TileTensorable

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
)

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

# Kernel signatures are fixed-arity, so the variadic output set is marshalled as
# a fixed pool of pointer args plus a runtime `n_active`. Each output must be its
# own pointer arg to be JIT-buffer-mapped onto the NSP; counts beyond the pool
# are split into back-to-back dispatches (real splits use 2-8 outputs).
comptime _DRAGONFLY_MAX_SPLIT_OUTPUTS: Int = 8

# Only the DMA thread issues transfers (matches concat / layer_norm / elemwise).
comptime _DMA_THREAD: UInt32 = UInt32(dma_thread_id())


def split_dma_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst0: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst3: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst4: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst5: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst6: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst7: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_byte_off: Array[UInt32, _DRAGONFLY_MAX_SPLIT_OUTPUTS],
    row_bytes: Array[UInt32, _DRAGONFLY_MAX_SPLIT_OUTPUTS],
    outer: Int,
    src_stride_bytes: Int,
    n_active: Int,
):
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != _DMA_THREAD:
        return

    # Partition the `outer` rows across cores; each core copies its slice of
    # every output. Slices are disjoint in the input (distinct rows and distinct
    # axis offsets), so no cross-core barrier is needed.
    var core = Int(npu_core_idx())
    var rows_per_core = ceildiv(outer, num_cores)
    var start_row = core * rows_per_core
    if start_row >= outer:
        return
    var rows = rows_per_core
    if start_row + rows > outer:
        rows = outer - start_row

    var dsts: Array[
        Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
        _DRAGONFLY_MAX_SPLIT_OUTPUTS,
    ] = [dst0, dst1, dst2, dst3, dst4, dst5, dst6, dst7]
    var in_b = src.unsafe_bitcast[UInt8]()
    var handles = Array[UInt32, _DRAGONFLY_MAX_SPLIT_OUTPUTS](fill=UInt32(0))

    for i in range(n_active):
        var rb = row_bytes[i]
        var src_b = in_b.unsafe_offset(Int(src_byte_off[i])).unsafe_offset(
            src_stride_bytes * start_row
        )
        var dst_b = (
            dsts[i].unsafe_bitcast[UInt8]().unsafe_offset(Int(rb) * start_row)
        )
        # dst row stride == row width (output is contiguous along the axis).
        handles[i] = DMAOps.submit_2d(
            thread_id,
            src_b,
            dst_b,
            UInt32(rows),
            rb,
            rb,
            UInt32(src_stride_bytes),
            0,
        )

    for i in range(n_active):
        _ = DMAOps.wait(handles[i])


@extensibility.register("mo.split", DRAGONFLY)
struct Split:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        //,
        _trace_name: StaticString,
        axis: Int,
    ](
        output: TensorTuple[*Outs],
        input: Some[Input & Tensor],
        split_sizes: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(input).dtype
        comptime rank = type_of(input).rank
        comptime assert type_of(split_sizes).rank == 1
        comptime for i in range(len(Outs)):
            comptime assert Outs[i].dtype == dtype, "unexpected output dtype"
            comptime assert Outs[i].rank == rank, "unexpected output rank"
        comptime ax = axis if axis >= 0 else axis + rank
        comptime assert (
            ax >= 0 and ax < rank
        ), "mo.split on QAIC: axis out of range"

        comptime esize = size_of[dtype]()

        # `inner` = elements per split-axis step (product of trailing dims);
        # `outer` = number of independent slabs before the axis.
        var input_tile = input.to_tile_tensor[dtype]()
        var inner = 1
        for i in range(ax + 1, rank):
            inner *= Int(input_tile.dim(i))
        var outer = 1
        for i in range(ax):
            outer *= Int(input_tile.dim(i))
        var in_axis = Int(input.shape()[ax].value())
        var src_stride_bytes = in_axis * inner * esize

        var in_ptr = (
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )

        comptime func = split_dma_kernel[
            dtype=dtype, num_cores=DRAGONFLY_NUM_CORES
        ]
        var compiled = ctx.compile_function[func]()

        comptime n = len(Outs)
        comptime MAX = _DRAGONFLY_MAX_SPLIT_OUTPUTS

        # Running prefix sum of axis sizes -> the input offset of each output.
        var axis_offset = 0
        comptime for base in range(0, n, MAX):
            comptime k = MAX if (n - base) >= MAX else (n - base)

            var src_off = Array[UInt32, MAX](fill=UInt32(0))
            var rbytes = Array[UInt32, MAX](fill=UInt32(0))
            # Pad unused pointer slots with a live output buffer: every pointer
            # arg is JIT-buffer-map-checked even when the kernel skips it.
            comptime assert conforms_to(type_of(output[base]), TileTensorable)
            var dp = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], MAX](
                fill=output[base]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )

            comptime for j in range(k):
                comptime idx = base + j
                comptime assert conforms_to(
                    type_of(output[idx]), TileTensorable
                )
                var o = Int(output[idx].shape()[ax].value())
                rbytes[j] = UInt32(o * inner * esize)
                src_off[j] = UInt32(axis_offset * inner * esize)
                dp[j] = (
                    output[idx]
                    .to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                )
                axis_offset += o

            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                in_ptr,
                dp[0],
                dp[1],
                dp[2],
                dp[3],
                dp[4],
                dp[5],
                dp[6],
                dp[7],
                src_off,
                rbytes,
                outer,
                src_stride_bytes,
                k,
            )
