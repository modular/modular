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
"""Dragonfly `mo.concat` registration.

Concatenation is pure data movement: input `i` (axis size `d_i`) maps to one
strided 2D copy into the output along `axis`:

    inner  = product of dims after axis (contiguous trailing block)
    outer  = product of dims before axis (number of slabs / rows)
    height = outer
    row    = d_i * inner * sizeof(dtype)   (== src row stride; input is dense)
    dst row stride = out_axis * inner * sizeof(dtype)   (out_axis = Sum d_i)
    dst base byte offset = (prefix sum of d_i) * inner * sizeof(dtype)

The whole concat is one kernel dispatch: the `outer` rows are partitioned across
the NSP cores, and each core issues one `DMAOps.submit_2d` per input for its row
slice (the NPU DMA engine does the transfer). For `axis == 0` `outer` is 1, so it
degenerates to one contiguous copy per input on a single core.
"""

import extensibility
from std.collections import Array
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import size_of
from std.utils.index import IndexList
from extensibility import Input, Output, Tensor, TensorTuple, TileTensorable

from qaic_max import NPUExecutionConfiguration

from qaic_std.target import (
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
)

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES
from qaic_std.dma import DMAOps

# Kernel signatures are fixed-arity, so the variadic input set is marshalled as a
# fixed pool of pointer args plus a runtime `n_active`. Each input must be its own
# pointer arg to be JIT-buffer-mapped onto the NSP; counts beyond the pool are
# split into back-to-back dispatches (real concats use 2-8 inputs).
comptime _DRAGONFLY_MAX_CONCAT_INPUTS: Int = 8

# Only the DMA thread issues transfers (matches layer_norm / elemwise).
comptime _DMA_THREAD: UInt32 = UInt32(dma_thread_id())


def concat_dma_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src0: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src3: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src4: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src5: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src6: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src7: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_byte_off: Array[UInt32, _DRAGONFLY_MAX_CONCAT_INPUTS],
    row_bytes: Array[UInt32, _DRAGONFLY_MAX_CONCAT_INPUTS],
    outer: Int,
    dst_stride_bytes: Int,
    n_active: Int,
):
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != _DMA_THREAD:
        return

    # Partition the `outer` rows across cores; each core copies its slice of
    # every input. Slices are disjoint in the output (distinct rows and distinct
    # axis offsets), so no cross-core barrier is needed.
    var core = Int(npu_core_idx())
    var rows_per_core = ceildiv(outer, num_cores)
    var start_row = core * rows_per_core
    if start_row >= outer:
        return
    var rows = rows_per_core
    if start_row + rows > outer:
        rows = outer - start_row

    var srcs: Array[
        Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
        _DRAGONFLY_MAX_CONCAT_INPUTS,
    ] = [src0, src1, src2, src3, src4, src5, src6, src7]
    var out_b = dst.unsafe_bitcast[UInt8]()
    var handles = Array[UInt32, _DRAGONFLY_MAX_CONCAT_INPUTS](fill=UInt32(0))

    for i in range(n_active):
        var rb = row_bytes[i]
        # Empty input (zero axis extent): nothing to copy. Its pointer is the
        # substituted live buffer, so skip it entirely (no zero-width DMA).
        if rb == 0:
            continue
        var src_b = (
            srcs[i].unsafe_bitcast[UInt8]().unsafe_offset(Int(rb) * start_row)
        )
        var dst_b = out_b.unsafe_offset(Int(dst_byte_off[i])).unsafe_offset(
            dst_stride_bytes * start_row
        )
        # src row stride == row width (input is contiguous along the axis).
        handles[i] = DMAOps.submit_2d(
            thread_id,
            src_b,
            dst_b,
            UInt32(rows),
            rb,
            UInt32(dst_stride_bytes),
            rb,
            0,
        )

    for i in range(n_active):
        if row_bytes[i] == 0:
            continue
        _ = DMAOps.wait(handles[i])


@extensibility.register("mo.concat", DRAGONFLY)
struct Concat:
    @staticmethod
    def execute[
        Ins: TypeList[Trait=Input & Tensor, ...],
        //,
        axis: Int,
    ](
        output: Some[Output & Tensor],
        inputs: TensorTuple[*Ins],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime for i in range(len(Ins)):
            comptime assert Ins[i].dtype == dtype, "unexpected input dtype"
            comptime assert Ins[i].rank == rank, "unexpected input rank"
        comptime ax = axis if axis >= 0 else axis + rank
        comptime assert (
            ax >= 0 and ax < rank
        ), "mo.concat on QAIC: axis out of range"

        comptime esize = size_of[dtype]()

        # `inner` = elements per concat-axis step (product of trailing dims);
        # `outer` = number of independent slabs before the axis.
        var output_tile = output.to_tile_tensor[dtype]()
        var inner = 1
        for i in range(ax + 1, rank):
            inner *= Int(output_tile.dim(i))
        var outer = 1
        for i in range(ax):
            outer *= Int(output_tile.dim(i))
        var out_axis = Int(output.shape()[ax].value())
        var dst_stride_bytes = out_axis * inner * esize

        var out_ptr = (
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr()
        )

        comptime func = concat_dma_kernel[
            dtype=dtype, num_cores=DRAGONFLY_NUM_CORES
        ]
        var compiled = ctx.compile_function[func]()

        comptime n = len(Ins)
        comptime MAX = _DRAGONFLY_MAX_CONCAT_INPUTS

        # A guaranteed-nonempty input pointer to substitute for empty inputs
        # and unused pool slots: a 0-element tensor's `unsafe_ptr()` is an
        # unmapped device pointer, and every kernel arg is JIT-buffer-map
        # checked even when the kernel copies 0 bytes from it. Find the first
        # input whose concat-axis extent is nonzero (concat always has at least
        # one such input, else the output is empty).
        comptime assert conforms_to(type_of(inputs[0]), TileTensorable)
        var live_ptr = (
            inputs[0]
            .to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        comptime for fi in range(n):
            if Int(inputs[fi].shape()[ax].value()) != 0:
                comptime assert conforms_to(type_of(inputs[fi]), TileTensorable)
                live_ptr = (
                    inputs[fi]
                    .to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                )
                break

        # Running prefix sum of axis sizes -> the output offset of each input.
        var axis_offset = 0
        comptime for base in range(0, n, MAX):
            comptime k = MAX if (n - base) >= MAX else (n - base)

            var dst_off = Array[UInt32, MAX](fill=UInt32(0))
            var rbytes = Array[UInt32, MAX](fill=UInt32(0))
            # Pad unused pointer slots with the live buffer (see above).
            var sp = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], MAX](
                fill=live_ptr
            )

            comptime for j in range(k):
                comptime idx = base + j
                var d = Int(inputs[idx].shape()[ax].value())
                rbytes[j] = UInt32(d * inner * esize)
                dst_off[j] = UInt32(axis_offset * inner * esize)
                # An empty (d==0) input contributes 0 bytes; pass the live
                # pointer so the JIT buffer-map check passes (the kernel skips
                # it via rbytes[j]==0 -> a 0-row/0-byte DMA).
                comptime assert conforms_to(
                    type_of(inputs[idx]), TileTensorable
                )
                sp[j] = (
                    inputs[idx]
                    .to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]() if d
                    != 0 else live_ptr
                )
                axis_offset += d

            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                out_ptr,
                sp[0],
                sp[1],
                sp[2],
                sp[3],
                sp[4],
                sp[5],
                sp[6],
                sp[7],
                dst_off,
                rbytes,
                outer,
                dst_stride_bytes,
                k,
            )
