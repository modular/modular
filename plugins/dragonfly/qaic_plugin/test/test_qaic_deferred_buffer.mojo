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
"""`DeferredBuffer` arguments mapped in-kernel through `enqueue_function`.

Every buffer here is larger than one NSP's mapping window or is mapped more
times than the window could hold at once, so none of these dispatches could
be recorded with the buffers as AUTO_MAP pointer arguments. The cases that
fit inside one window live in `test_qaic_deferred_buffer_small.mojo`, which
runs under `//...`.

To run (requires dragonfly hardware):
    mojo test_qaic_deferred_buffer.mojo
"""

from std.memory.alloc import unsafe_alloc
from std.testing import TestSuite, assert_equal

from max.gpu.host import DeviceContext, Dim

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_gpu_info
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer, core_map, unsafe_unmap
from qaic_max.target import (
    hvx_mask,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)

comptime _MiB = 1024 * 1024
# The target's core count, as the kernels' `DRAGONFLY_NUM_CORES` reads it
# (this package cannot import the kernels' utils): aic100 has 16 cores,
# aic200 has 4.
comptime _NUM_CORES = default_qaic_gpu_info().sm_count
comptime _CORE_MAP_THREADS = num_hvx_threads()

# 4 GiB of uint32 split into one 256 MiB slice per core.
comptime _SLICE_ELEMS = 256 * _MiB // 4
comptime _TOTAL_ELEMS = _SLICE_ELEMS * _NUM_CORES
# Each core walks its slice through 64 MiB windows.
comptime _WINDOW_ELEMS = 64 * _MiB // 4
comptime _WINDOWS_PER_SLICE = _SLICE_ELEMS // _WINDOW_ELEMS


# Element `i` of core `c`'s slice holds `i ^ (c << 28)`. Slice indices fit in
# 26 bits, so the pattern names both the core and the offset.
@inline(.always)
def _pattern(core: Int, i: Int) -> UInt32:
    return UInt32(i) ^ (UInt32(core) << 28)


def windowed_fill_kernel(buf: DeferredBuffer[DType.uint32]):
    var core = npu_core_idx()
    for w in range(_WINDOWS_PER_SLICE):
        var first = w * _WINDOW_ELEMS
        var span = buf.map(UInt64(core * _SLICE_ELEMS + first), _WINDOW_ELEMS)
        var p = span.unsafe_ptr()
        for i in range(_WINDOW_ELEMS):
            p.unsafe_offset(i)[] = _pattern(core, first + i)


def test_windowed_fill() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_TOTAL_ELEMS)
    var kernel = ctx.compile_function[windowed_fill_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        grid_dim=Dim(_NUM_CORES),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var host = unsafe_alloc[UInt32](_TOTAL_ELEMS)
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    var mismatches = 0
    for c in range(_NUM_CORES):
        for i in range(_SLICE_ELEMS):
            if host.unsafe_offset(c * _SLICE_ELEMS + i)[] != _pattern(c, i):
                mismatches += 1
    host.unsafe_free()
    assert_equal(mismatches, 0)


# The host fills the buffer, the kernel reads it back through windows and
# reduces each window to one word.
def windowed_reduce_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    var core = npu_core_idx()
    for w in range(_WINDOWS_PER_SLICE):
        var first = w * _WINDOW_ELEMS
        var span = buf.map(UInt64(core * _SLICE_ELEMS + first), _WINDOW_ELEMS)
        var p = span.unsafe_ptr()
        var sum = UInt32(0)
        for i in range(_WINDOW_ELEMS):
            sum += p.unsafe_offset(i)[]
        dst.unsafe_offset(core * _WINDOWS_PER_SLICE + w)[] = sum


def test_windowed_reduce() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_TOTAL_ELEMS)
    var host = unsafe_alloc[UInt32](_TOTAL_ELEMS)
    for i in range(_TOTAL_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var out = ctx.enqueue_create_buffer[DType.uint32](
        _NUM_CORES * _WINDOWS_PER_SLICE
    )
    var kernel = ctx.compile_function[windowed_reduce_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        out,
        grid_dim=Dim(_NUM_CORES),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var sums = unsafe_alloc[UInt32](_NUM_CORES * _WINDOWS_PER_SLICE)
    ctx.enqueue_copy(sums, out)
    ctx.synchronize()
    for c in range(_NUM_CORES):
        for w in range(_WINDOWS_PER_SLICE):
            # Element i holds i, so a window sums as an arithmetic series.
            var first = UInt64(c) * UInt64(_SLICE_ELEMS) + UInt64(w) * UInt64(
                _WINDOW_ELEMS
            )
            var count = UInt64(_WINDOW_ELEMS)
            var expected = UInt32(first * count + count * (count - 1) // 2)
            assert_equal(
                sums.unsafe_offset(c * _WINDOWS_PER_SLICE + w)[], expected
            )
    sums.unsafe_free()
    host.unsafe_free()


# 20 distinct 256 MiB windows per core in one dispatch: more than one NSP's
# window holds at once. Only unmapping each one before the next keeps the
# dispatch alive.
comptime _RECLAIM_WINDOW_ELEMS = 256 * _MiB // 4
comptime _RECLAIM_WINDOWS = 20


def va_reclaim_kernel(buf: DeferredBuffer[DType.uint32]):
    var core = npu_core_idx()
    for w in range(_RECLAIM_WINDOWS):
        var span = buf.map(
            UInt64(w) * _RECLAIM_WINDOW_ELEMS, _RECLAIM_WINDOW_ELEMS
        )
        span.unsafe_ptr().unsafe_offset(core)[] = UInt32(w + 1)


def test_va_reclaim_single_dispatch() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](
        _RECLAIM_WINDOW_ELEMS * _RECLAIM_WINDOWS
    )
    var kernel = ctx.compile_function[va_reclaim_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        grid_dim=Dim(_NUM_CORES),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var host = unsafe_alloc[UInt32](_NUM_CORES)
    for w in range(_RECLAIM_WINDOWS):
        ctx.enqueue_copy(
            host,
            buf.create_sub_buffer[DType.uint32](
                w * _RECLAIM_WINDOW_ELEMS, _NUM_CORES
            ),
        )
        ctx.synchronize()
        for c in range(_NUM_CORES):
            assert_equal(host.unsafe_offset(c)[], UInt32(w + 1))
    host.unsafe_free()


# One 256 MiB mapping per core, shared by its four vector threads, each filling a
# quarter.
comptime _QUARTER_ELEMS = _SLICE_ELEMS // _CORE_MAP_THREADS


def core_map_fill_kernel(buf: DeferredBuffer[DType.uint32]):
    var core = npu_core_idx()
    var t = npu_thread_idx()
    with core_map(buf, UInt64(core) * _SLICE_ELEMS, _SLICE_ELEMS) as s:
        var p = s.unsafe_ptr()
        var first = t * _QUARTER_ELEMS
        for i in range(first, first + _QUARTER_ELEMS):
            p.unsafe_offset(i)[] = _pattern(core, i)


def test_core_map_shared() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_TOTAL_ELEMS)
    var kernel = ctx.compile_function[core_map_fill_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        grid_dim=Dim(_NUM_CORES),
        block_dim=Dim(hvx_mask()),
    )
    ctx.synchronize()

    var host = unsafe_alloc[UInt32](_TOTAL_ELEMS)
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    var mismatches = 0
    for c in range(_NUM_CORES):
        for i in range(_SLICE_ELEMS):
            if host.unsafe_offset(c * _SLICE_ELEMS + i)[] != _pattern(c, i):
                mismatches += 1
    host.unsafe_free()
    assert_equal(mismatches, 0)


# A 5 GiB uint8 buffer read at an element offset past 2^32: `map`'s offset
# is a full 64-bit element count, so the region maps through it directly.
# The host writes the pattern through a sub-buffer view; the kernel maps the
# region and copies it out.
comptime _U8_TOTAL_ELEMS = 5 * 1024 * _MiB
comptime _U8_PAST_ELEMS = 64 * _MiB
comptime _U8_OFF = _U8_TOTAL_ELEMS - _U8_PAST_ELEMS


def unsafe_map_past_4gib_kernel(
    buf: DeferredBuffer[DType.uint8],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    # UInt64 arithmetic end to end: the offset (5301600256) is past both the
    # device's 32-bit Int and the 2^32-element mark.
    comptime off = (
        UInt64(5) * UInt64(1024) * UInt64(_MiB) - UInt64(64) * UInt64(_MiB)
    )
    var p = buf.unsafe_map(off, _U8_PAST_ELEMS)
    for i in range(_U8_PAST_ELEMS):
        dst.unsafe_offset(i)[] = p.unsafe_offset(i)[]
    unsafe_unmap(p)


def map_past_4gib_kernel(
    buf: DeferredBuffer[DType.uint8],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    # The safe `map` with a 64-bit element offset past 2^32: the span owns
    # the mapping and releases it on destruction.
    comptime off = (
        UInt64(5) * UInt64(1024) * UInt64(_MiB) - UInt64(64) * UInt64(_MiB)
    )
    var span = buf.map(off, _U8_PAST_ELEMS)
    var p = span.unsafe_ptr()
    for i in range(_U8_PAST_ELEMS):
        dst.unsafe_offset(i)[] = p.unsafe_offset(i)[]


def test_map_past_4gib() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint8](_U8_TOTAL_ELEMS)
    var host = unsafe_alloc[UInt8](_U8_PAST_ELEMS)
    for i in range(_U8_PAST_ELEMS):
        host.unsafe_offset(i)[] = UInt8(i ^ 0xA5)
    ctx.enqueue_copy(
        buf.create_sub_buffer[DType.uint8](_U8_OFF, _U8_PAST_ELEMS), host
    )
    ctx.synchronize()

    var out = ctx.enqueue_create_buffer[DType.uint8](_U8_PAST_ELEMS)
    var kernel = ctx.compile_function[map_past_4gib_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        out,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var got = unsafe_alloc[UInt8](_U8_PAST_ELEMS)
    ctx.enqueue_copy(got, out)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_U8_PAST_ELEMS):
        if got.unsafe_offset(i)[] != host.unsafe_offset(i)[]:
            mismatches += 1
    got.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def test_unsafe_map_past_4gib() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint8](_U8_TOTAL_ELEMS)
    var host = unsafe_alloc[UInt8](_U8_PAST_ELEMS)
    for i in range(_U8_PAST_ELEMS):
        host.unsafe_offset(i)[] = UInt8(i ^ 0x5A)
    ctx.enqueue_copy(
        buf.create_sub_buffer[DType.uint8](_U8_OFF, _U8_PAST_ELEMS), host
    )
    ctx.synchronize()

    var out = ctx.enqueue_create_buffer[DType.uint8](_U8_PAST_ELEMS)
    var kernel = ctx.compile_function[unsafe_map_past_4gib_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        out,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var got = unsafe_alloc[UInt8](_U8_PAST_ELEMS)
    ctx.enqueue_copy(got, out)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_U8_PAST_ELEMS):
        if got.unsafe_offset(i)[] != host.unsafe_offset(i)[]:
            mismatches += 1
    got.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
