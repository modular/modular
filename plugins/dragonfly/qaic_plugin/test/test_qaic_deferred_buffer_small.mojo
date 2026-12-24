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
"""`DeferredBuffer` arguments mapped in-kernel, small enough for `//...`.

The cases here use buffers of a few MiB, so they exercise the same
deferred-map path as the window-exceeding cases in
`test_qaic_deferred_buffer.mojo` without holding gigabytes of device memory.

To run (requires dragonfly hardware):
    mojo test_qaic_deferred_buffer_small.mojo
"""

from std.memory.alloc import unsafe_alloc
from std.testing import TestSuite, assert_equal

from max.gpu.host import DeviceContext, Dim

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer, core_map, unsafe_unmap
from qaic_max.target import hvx_mask, npu_thread_idx, num_hvx_threads

comptime _MiB = 1024 * 1024
comptime _ELEMS = 2 * _MiB // 4
comptime _MAP_SKEW_ELEMS = (1 << 16) // 4 + 3
comptime _CORE_MAP_THREADS = num_hvx_threads()
comptime _QUARTER_ELEMS = _ELEMS // _CORE_MAP_THREADS


def copy_through_map_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    var span = buf.map(UInt64(0), _ELEMS)
    var p = span.unsafe_ptr()
    for i in range(_ELEMS):
        dst.unsafe_offset(i)[] = p.unsafe_offset(i)[]


def map_at_odd_offset_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    # 3 elements past a 64 KiB granule: the mapping rounds down to the
    # granule and the pointer advances past the skew.
    var span = buf.map(UInt64(_MAP_SKEW_ELEMS), _ELEMS - _MAP_SKEW_ELEMS)
    var p = span.unsafe_ptr()
    for i in range(_ELEMS - _MAP_SKEW_ELEMS):
        dst.unsafe_offset(i)[] = p.unsafe_offset(i)[]


def test_map_at_odd_offset() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var host = unsafe_alloc[UInt32](_ELEMS)
    for i in range(_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x3C3C0000)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var dst = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var kernel = ctx.compile_function[map_at_odd_offset_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        dst,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var out = unsafe_alloc[UInt32](_ELEMS)
    ctx.enqueue_copy(out, dst)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_ELEMS - _MAP_SKEW_ELEMS):
        if out.unsafe_offset(i)[] != host.unsafe_offset(_MAP_SKEW_ELEMS + i)[]:
            mismatches += 1
    out.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def test_map_read() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var host = unsafe_alloc[UInt32](_ELEMS)
    for i in range(_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x5A5A0000)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var dst = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var kernel = ctx.compile_function[copy_through_map_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        dst,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var out = unsafe_alloc[UInt32](_ELEMS)
    ctx.enqueue_copy(out, dst)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_ELEMS):
        if out.unsafe_offset(i)[] != host.unsafe_offset(i)[]:
            mismatches += 1
    out.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def fill_through_map_kernel(buf: DeferredBuffer[DType.uint32]):
    var span = buf.map(UInt64(0), _ELEMS)
    var p = span.unsafe_ptr()
    for i in range(_ELEMS):
        p.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x3C3C0000)


def test_map_write() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var kernel = ctx.compile_function[fill_through_map_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var host = unsafe_alloc[UInt32](_ELEMS)
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_ELEMS):
        if host.unsafe_offset(i)[] != UInt32(i) ^ UInt32(0x3C3C0000):
            mismatches += 1
    host.unsafe_free()
    assert_equal(mismatches, 0)


# A sub-buffer view passed as a deferred argument: the kernel maps from the
# view's start, so it must read the view's data, not the allocation's.
comptime _VIEW_START = _ELEMS // 4
comptime _VIEW_ELEMS = _ELEMS // 2


def sub_buffer_map_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    var span = buf.map(UInt64(0), _VIEW_ELEMS)
    var p = span.unsafe_ptr()
    for i in range(_VIEW_ELEMS):
        dst.unsafe_offset(i)[] = p.unsafe_offset(i)[]


def test_map_sub_buffer() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var host = unsafe_alloc[UInt32](_ELEMS)
    for i in range(_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var view = buf.create_sub_buffer[DType.uint32](_VIEW_START, _VIEW_ELEMS)
    var dst = ctx.enqueue_create_buffer[DType.uint32](_VIEW_ELEMS)
    var kernel = ctx.compile_function[sub_buffer_map_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(view),
        dst,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var out = unsafe_alloc[UInt32](_VIEW_ELEMS)
    ctx.enqueue_copy(out, dst)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_VIEW_ELEMS):
        if out.unsafe_offset(i)[] != UInt32(_VIEW_START + i):
            mismatches += 1
    out.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def core_map_fill_kernel(buf: DeferredBuffer[DType.uint32]):
    var t = npu_thread_idx()
    with core_map(buf, UInt64(0), _ELEMS) as s:
        var p = s.unsafe_ptr()
        var first = t * _QUARTER_ELEMS
        for i in range(first, first + _QUARTER_ELEMS):
            p.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x6B6B0000)


def map_same_region_repeatedly_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    # The same 2 MiB region mapped and released 2000 times over: each
    # mapping is unmapped before the next, so the window never holds two.
    for _ in range(2000):
        var span = buf.map(UInt64(0), _ELEMS)
        var p = span.unsafe_ptr()
        dst.unsafe_offset(0)[] = p.unsafe_offset(0)[]


def test_map_same_region_repeatedly() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var host = unsafe_alloc[UInt32](_ELEMS)
    for i in range(_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x7A7A0000)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var dst = ctx.enqueue_create_buffer[DType.uint32](1)
    var kernel = ctx.compile_function[map_same_region_repeatedly_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        dst,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()
    host.unsafe_free()


def test_core_map_small() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var kernel = ctx.compile_function[core_map_fill_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        grid_dim=Dim(1),
        block_dim=Dim(hvx_mask()),
    )
    ctx.synchronize()

    var host = unsafe_alloc[UInt32](_ELEMS)
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_ELEMS):
        if host.unsafe_offset(i)[] != UInt32(i) ^ UInt32(0x6B6B0000):
            mismatches += 1
    host.unsafe_free()
    assert_equal(mismatches, 0)


def unsafe_map_two_regions_kernel(
    buf: DeferredBuffer[DType.uint32],
    dst: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    # Two regions held mapped at once through the unmanaged pair, released in
    # reverse order: a fixed table of slots the caller owns.
    var lo = buf.unsafe_map(UInt64(0), _QUARTER_ELEMS)
    var hi = buf.unsafe_map(UInt64(_ELEMS - _QUARTER_ELEMS), _QUARTER_ELEMS)
    for i in range(_QUARTER_ELEMS):
        dst.unsafe_offset(i)[] = lo.unsafe_offset(i)[] ^ hi.unsafe_offset(i)[]
    unsafe_unmap(hi)
    unsafe_unmap(lo)
    # The window must take a fresh mapping once both are released.
    var again = buf.unsafe_map(UInt64(0), _ELEMS)
    for i in range(_QUARTER_ELEMS):
        dst.unsafe_offset(i)[] ^= again.unsafe_offset(i)[]
    unsafe_unmap(again)


def test_unsafe_map_unmap() raises:
    var ctx = DeviceContext.qaic(0)
    var buf = ctx.enqueue_create_buffer[DType.uint32](_ELEMS)
    var host = unsafe_alloc[UInt32](_ELEMS)
    for i in range(_ELEMS):
        host.unsafe_offset(i)[] = UInt32(i) ^ UInt32(0x7A7A0000)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()

    var dst = ctx.enqueue_create_buffer[DType.uint32](_QUARTER_ELEMS)
    var kernel = ctx.compile_function[unsafe_map_two_regions_kernel]()
    ctx.enqueue_function(
        kernel,
        qaic_deferred(buf),
        dst,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var out = unsafe_alloc[UInt32](_QUARTER_ELEMS)
    ctx.enqueue_copy(out, dst)
    ctx.synchronize()
    var mismatches = 0
    for i in range(_QUARTER_ELEMS):
        # (lo ^ hi) ^ lo, with the second mapping re-reading lo.
        var hi = UInt32(_ELEMS - _QUARTER_ELEMS + i) ^ UInt32(0x7A7A0000)
        if out.unsafe_offset(i)[] != hi:
            mismatches += 1
    out.unsafe_free()
    host.unsafe_free()
    assert_equal(mismatches, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
