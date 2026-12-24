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
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import qshim_get_base_vtcm_addr
from qaic_max.target import (
    hmx_thread_id,
    npu_thread_idx,
    num_hvx_threads,
)
from std.testing import TestSuite

from qaic_max.sync import sync_threads

comptime DT = DType.float16
comptime W = 32  # HVX fp16 lanes; a full vector, and load-bearing
comptime NHVX = num_hvx_threads()  # 4 on aic100, 8 on aic200
comptime STRIDE = 256  # per-thread element offset
comptime DST = 1024  # store base
comptime SCALE = Scalar[DT](0.125)  # the broadcast lowers to `vsplat`
comptime BN = 8  # rows in the tile, so 2 rows per thread
comptime D = W  # head dim: one column vector per row


# No barriers: PASS
def _no_barrier():
    """All threads execute HVX and nothing waits on anyone."""
    var tid = Int(npu_thread_idx())
    var v = Pointer[Scalar[DT], MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
    )
    var x = v.unsafe_load[width=W](tid * STRIDE) * SIMD[DT, W](SCALE)
    v.unsafe_store[width=W](DST + tid * STRIDE, x)


def test_no_barrier() raises:
    with DeviceContext.qaic() as ctx:
        var f = ctx.compile_function[_no_barrier]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            f,
        )
        ctx.synchronize()


# HVX after barriers: PASS
# May hang depending on compiler optimizations.
def _hvx_after_barrier():
    """HVX after the barrier: the starved thread waits on threads that have
    already left it and will run to completion, so a unit is released."""
    var tid = Int(npu_thread_idx())
    var v = Pointer[Scalar[DT], MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
    )
    sync_threads(UInt32(tid))
    var x = v.unsafe_load[width=W](tid * STRIDE) * SIMD[DT, W](SCALE)
    v.unsafe_store[width=W](DST + tid * STRIDE, x)


def test_hvx_after_barrier() raises:
    with DeviceContext.qaic() as ctx:
        var f = ctx.compile_function[_hvx_after_barrier]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            f,
        )
        ctx.synchronize()


# HVX before barrier: HANGS
def _hvx_before_barrier():
    var tid = Int(npu_thread_idx())
    var v = Pointer[Scalar[DT], MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
    )
    var x = v.unsafe_load[width=W](tid * STRIDE) * SIMD[DT, W](SCALE)
    v.unsafe_store[width=W](DST + tid * STRIDE, x)
    sync_threads(UInt32(tid))


def test_hvx_before_barrier() raises:
    with DeviceContext.qaic() as ctx:
        var f = ctx.compile_function[_hvx_before_barrier]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            f,
        )
        ctx.synchronize()


# HVX before barrier but one unused HVX: PASS
def _one_fewer_hvx_thread():
    comptime FEWER_MASK = UInt32(
        ((1 << (NHVX - 1)) - 1) | (1 << hmx_thread_id())
    )
    var tid = Int(npu_thread_idx())
    if tid == NHVX - 1:
        return
    var v = Pointer[Scalar[DT], MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
    )
    var x = v.unsafe_load[width=W](tid * STRIDE) * SIMD[DT, W](SCALE)
    v.unsafe_store[width=W](DST + tid * STRIDE, x)
    sync_threads[Int(FEWER_MASK)](UInt32(tid))


def test_one_fewer_hvx_thread() raises:
    with DeviceContext.qaic() as ctx:
        var f = ctx.compile_function[_one_fewer_hvx_thread]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            f,
        )
        ctx.synchronize()


# HVX after barrier, moved before it by the compiler: HANGS
# Switching _pad_rows to no_inline fixes the hang.
@inline(.always)
def _pad_rows(
    v: Pointer[Scalar[DT], MutUnsafeAnyOrigin],
    tid: Int,
    is_hvx: Bool,
    kv_rows: Int,
    stage: Int,
):
    if is_hvx and kv_rows < BN - stage:
        var rpt = BN // NHVX
        var fill = SIMD[DT, W](SCALE)
        for r in range(tid * rpt, tid * rpt + rpt):
            if r >= kv_rows:
                v.unsafe_store[width=W](stage * BN * D + r * D, fill)


def _hvx_hoisted_by_compiler():
    comptime STAGES = 4  # guarded blocks, one per barrier; 4 is load-bearing
    var v = Pointer[Scalar[DT], MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
    )
    var kv_rows = Int(v.unsafe_bitcast[Int32]().unsafe_load[width=1](0))
    var tid = Int(npu_thread_idx())
    var is_hvx = tid < NHVX
    if not (is_hvx or tid == Int(hmx_thread_id())):
        return
    comptime for stage in range(STAGES):
        _pad_rows(v, tid, is_hvx, kv_rows, stage)
        sync_threads(UInt32(tid))


def test_hvx_hoisted_by_compiler() raises:
    with DeviceContext.qaic() as ctx:
        var f = ctx.compile_function[_hvx_hoisted_by_compiler]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            f,
        )
        ctx.synchronize()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
