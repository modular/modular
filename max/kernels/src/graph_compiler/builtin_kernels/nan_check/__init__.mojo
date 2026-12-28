# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""NaN/Inf detection kernels for the max-debug.nan-check feature.

These kernels are registered as custom ops in the `kernels` package and
inserted by the NanCheckPass compiler pass. The architecture is:

1. nan_check_count: read-only reduction that counts NaN/Inf values in a
   floating-point tensor. Outputs two single-element int32 tensors with
   the counts. CPU: vectorized scan with atomics. GPU: parallel reduction.

2. nan_check_raise: host-side kernel that reads the NaN/Inf counts
   (transferred to host via mo.transfer for GPU graphs) and raises a
   diagnostic error if any are non-zero.
"""

from max.algorithm import elementwise
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.host.info import is_cpu
from std.memory import alloc
from std.memory.alloc import Layout as AllocLayout
from std.atomic import Atomic
from std.sys import simd_width_of
from std.utils.numerics import isinf, isnan

from std.math import ceildiv

from std.utils.coord import Coord
from layout import TileTensor


@__name(t"nan_check_gpu_{dtype}")
def _nan_check_gpu_kernel[
    dtype: DType,
](
    src_ptr: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    total_elements: Int32,
    out_nan: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    out_inf: MutPointer[Int32, MutUnsafeUntrackedOrigin],
):
    """GPU kernel: count NaN/Inf values via parallel reduction."""
    @__address_space(.shared)
    var nan_local = Array[Int32, 1](uninitialized=True)
    @__address_space(.shared)
    var inf_local = Array[Int32, 1](uninitialized=True)
    if thread_idx.x == 0:
        nan_local[0] = Int32(0)
        inf_local[0] = Int32(0)
    barrier()

    var _total_elements = Int(total_elements)
    var tid = block_idx.x * block_dim.x + thread_idx.x
    var my_nan = Int32(0)
    var my_inf = Int32(0)
    if tid < _total_elements:
        var val = src_ptr.unsafe_load(tid)
        if isnan(val):
            my_nan = Int32(1)
        elif isinf(val):
            my_inf = Int32(1)
    if my_nan > 0:
        _ = Atomic.fetch_add(nan_local.ptr(), my_nan)
    if my_inf > 0:
        _ = Atomic.fetch_add(inf_local.ptr(), my_inf)

    barrier()

    if thread_idx.x == 0:
        if nan_local[0] > 0:
            _ = Atomic.fetch_add(out_nan, nan_local[0])
        if inf_local[0] > 0:
            _ = Atomic.fetch_add(out_inf, inf_local[0])


def nan_check_count[
    dtype: DType,
    //,
](
    nan_count_out: TileTensor[mut=True, .int32, ...],
    inf_count_out: TileTensor[mut=True, .int32, ...],
    input: TileTensor[dtype, ...],
    ctx: DeviceContext,
) raises:
    """Counts NaN/Inf values in a floating-point tensor.

    Read-only: does not modify the input tensor. Outputs two single-element
    int32 tensors with the NaN and Inf counts. No D2H transfer or
    synchronization is performed: the counts stay on the same device as
    the input.
    """
    # The tensors are indexed as flat pointers; a non-pointer storage policy
    # aborts here at run time.
    var total = input.num_elements()
    var input_ptr = input.unsafe_ptr().as_imm()
    var out_nan_ptr = nan_count_out.unsafe_ptr()
    var out_inf_ptr = inf_count_out.unsafe_ptr()

    comptime if ctx.target.is_cpu():
        # CPU path: vectorized scan using elementwise with atomic accumulators.
        var nan_acc = alloc(AllocLayout[Int32](length=1)).into_managed()
        var inf_acc = alloc(AllocLayout[Int32](length=1)).into_managed()

        var nan_acc_ptr = nan_acc.unsafe_ptr()
        var inf_acc_ptr = inf_acc.unsafe_ptr()

        nan_acc_ptr[] = Int32(0)
        inf_acc_ptr[] = Int32(0)

        @inline(.always)
        def scan[width: Int, alignment: Int = 1](idx: Coord) {var}:
            var flat = idx[0].value()
            var val = input_ptr.unsafe_load[width=width](flat)
            var nans = isnan(val).cast[.int32]().reduce_add()
            var infs = isinf(val).cast[.int32]().reduce_add()
            if nans > 0:
                _ = Atomic.fetch_add(nan_acc_ptr, nans)
            if infs > 0:
                _ = Atomic.fetch_add(inf_acc_ptr, infs)

        elementwise[simd_width_of[dtype]()](scan, Coord(total), ctx)

        out_nan_ptr[] = nan_acc_ptr[]
        out_inf_ptr[] = inf_acc_ptr[]
    else:
        # GPU path: parallel reduction writing directly to output tensors.
        # Zero the output counts first via a single-thread init kernel,
        # then run the reduction that atomically accumulates into them.
        var gpu_ctx = ctx

        @__name(t"nan_check_zero_counts")
        def zero_counts(
            nan_ptr: MutPointer[Int32, MutUnsafeUntrackedOrigin],
            inf_ptr: MutPointer[Int32, MutUnsafeUntrackedOrigin],
        ):
            nan_ptr[] = Int32(0)
            inf_ptr[] = Int32(0)

        gpu_ctx.enqueue_function[zero_counts](
            out_nan_ptr,
            out_inf_ptr,
            execution_config=GridBlockLaunchConfig(
                grid_dim=1,
                block_dim=1,
            ),
        )

        # `ceildiv(0, BLOCK) == 0`, and a zero-sized grid launch is rejected.
        if total == 0:
            return

        comptime BLOCK = 256
        var grid = ceildiv(total, BLOCK)

        comptime kernel = _nan_check_gpu_kernel[dtype]
        gpu_ctx.enqueue_function[kernel](
            input_ptr,
            Int32(total),
            out_nan_ptr,
            out_inf_ptr,
            execution_config=GridBlockLaunchConfig(
                grid_dim=grid,
                block_dim=BLOCK,
            ),
        )


def nan_check_raise[
    label: StaticString,
    type_str: StaticString,
](
    nan_count: TileTensor[.int32, ...],
    inf_count: TileTensor[.int32, ...],
) raises:
    """Raises an error if NaN or Inf counts are non-zero.

    Reads two single-element int32 tensors on the host and raises a
    diagnostic error if either is > 0.
    """
    var nans = Int(nan_count.unsafe_ptr()[])
    var infs = Int(inf_count.unsafe_ptr()[])
    if nans > 0 or infs > 0:
        raise Error(
            String(
                t"NaN/Inf detected in '{label}' ({type_str}): {nans} NaN, "
                t"{infs} Inf"
            )
        )
