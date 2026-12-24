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
"""Shared scaffolding for the multi-rank qshmem collective tests.

Only the mechanical parts every one of those tests repeats verbatim: turning
device buffers into the type-erased pointer array the collective entry points
take, the visible-device guard that lets the tests skip rather than fail on a
box with too few devices, and the stand-in for the experts between an EP
dispatch and its combine. Anything a test is actually asserting stays in the
test.
"""

from std.math import align_down

from max.gpu.host import DeviceBuffer, DeviceContextArray

from qaic_max import NPUExecutionConfiguration, DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max.target import npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from qaic_max.dma import DMAOps


def qshmem_test_ptrs[
    dtype: DType, n: Int, //
](mut bufs: Array[DeviceBuffer[dtype], n]) -> Array[
    MutPointer[NoneType, MutAnyOrigin], n
]:
    """Type-erases `n` device buffers into the pointer array the collectives
    take, in rank order."""
    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var ptrs = Array[RawPtr, n](
        fill_with=lambda i {ref}: bufs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    return ptrs^


def qshmem_test_contexts[
    n: Int
]() raises -> DeviceContextArray[n, default_qaic_accelerator()]:
    """One context per rank, devices `0..n-1` in rank order."""
    comptime Ctx = DeviceContext[default_qaic_accelerator()]

    def make_ctx(i: Int) raises -> Ctx:
        return Ctx(device_id=i, api="qaic")

    var ctxs = Array[Ctx, n](fill_with=make_ctx)
    return DeviceContextArray[n, default_qaic_accelerator()](ctxs^)


def qshmem_test_has_devices(name: StaticString, needed: Int) raises -> Bool:
    """True when at least `needed` QAIC devices are visible.

    Prints why it is skipping when they are not: these tests are `manual` and
    run on whatever the box has, so a 4-rank test on a 2-device box should say
    so rather than fail.
    """
    var found = DeviceContext.number_of_devices(api="qaic")
    if found < needed:
        print(
            "Skipping",
            name,
            ": needs",
            needed,
            "QAIC devices, found",
            found,
        )
        return False
    return True


def _ep_add_expert_kernel(
    tokens: Pointer[Float16, MutUnsafeAnyOrigin],
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    starts: Pointer[UInt32, MutUnsafeAnyOrigin],
    local: Int,
    first_expert: Int,
    hidden: Int,
):
    if Int(npu_thread_idx()) != 0:
        return
    comptime CHUNK_ROWS = 16
    comptime WIDTH = 64
    var vtcm = VTCMAllocator()
    var buf = vtcm.alloc[Float16](CHUNK_ROWS * hidden)
    for e in range(local):
        var expert = Float16(first_expert + e)
        var row = Int(starts.unsafe_offset(e)[])
        var end = Int(starts.unsafe_offset(e + 1)[])
        while row < end:
            var nelems = min(CHUNK_ROWS, end - row) * hidden
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    tokens.unsafe_offset(row * hidden).unsafe_bitcast[UInt8](),
                    2 * nelems,
                    buf.unsafe_bitcast[UInt8](),
                    0,
                )
            )
            var vec_elems = align_down(nelems, WIDTH)
            for i in range(0, vec_elems, WIDTH):
                buf.unsafe_store[WIDTH](
                    i,
                    buf.unsafe_load[WIDTH](i)
                    + SIMD[DType.float16, WIDTH](expert),
                )
            for i in range(vec_elems, nelems):
                buf.unsafe_offset(i)[] = buf.unsafe_offset(i)[] + expert
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    buf.unsafe_bitcast[UInt8](),
                    2 * nelems,
                    c.unsafe_offset(row * hidden).unsafe_bitcast[UInt8](),
                    0,
                )
            )
            row += CHUNK_ROWS


def ep_add_expert_ids(
    c: DeviceBuffer[DType.float16],
    tokens: DeviceBuffer[DType.float16],
    expert_start_indices: DeviceBuffer[DType.uint32],
    local: Int,
    first_expert: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """Enqueues `c = tokens + e` for every row an EP dispatch received, `e`
    the global id of the expert the row went to: rows
    `[expert_start_indices[j], expert_start_indices[j + 1])` went to
    `first_expert + j`.

    An expert that is not the identity, so a combine that swaps two of a
    token's slots fails a check that a plain copy back would pass.
    """
    var compiled = ctx.compile_function[_ep_add_expert_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        compiled,
        tokens,
        c,
        expert_start_indices,
        local,
        first_expert,
        hidden,
    )
