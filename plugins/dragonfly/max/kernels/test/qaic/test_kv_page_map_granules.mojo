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
# The deferred-KV mappers map whole granules: scattered and boundary-crossing
# blocks, more than the granule cap, read the right elements from aligned and
# skewed buffers, and the page map stays within its cap.

from std.memory import stack_allocation
from std.testing import assert_equal, assert_true

from max.gpu.host import DeviceContext, Dim

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import npu_thread_idx

from builtin_kernels.qaic.kv_cache.deferred import (
    KV_MAP_GRANULE_BYTES,
    KV_MAP_PHASE_UNKNOWN,
    KVBlockMapping,
    KVPageMap,
    granule_window,
    granules_spanned,
)
from builtin_kernels.qaic.kv_cache.row_map import RowRunMap


# A 1.5 MiB block: the tenth of them crosses the first 16 MiB boundary.
comptime _BLOCK = 393216
comptime _BLOCKS = 128
comptime _ELEMS = _BLOCKS * _BLOCK
# Elements the offset buffer starts past a granule boundary (1 MiB).
comptime _SKEW = 262144
# A skew below the 64 KiB a mapping starts on (8 KiB).
comptime _SMALL_SKEW = 2048
comptime _SCATTERED = 128
comptime _N = _SCATTERED + 8
comptime _CAP = 6
comptime _ROW = 64
# Out words per block id, and the trailing piece count.
comptime _WORDS = 9
comptime _OUT = _N * _WORDS + 1

comptime _Map = KVPageMap[DType.uint32, 64, KV_MAP_GRANULE_BYTES // 64, _CAP]


def granule_kernel(
    buf: DeferredBuffer[DType.uint32],
    ids: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_p: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    if npu_thread_idx() != 0:
        return

    # `address`: least recently used windows leave as the cap fills.
    var map = _Map(buf, _BLOCK)
    for i in range(_N):
        var va = map.address(Int(ids.unsafe_offset(i)[]), ids, i, _N)
        var p = Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=va)
        out_p.unsafe_offset(i * _WORDS)[] = p[]
        out_p.unsafe_offset(i * _WORDS + 1)[] = p.unsafe_offset(_BLOCK - 1)[]
        out_p.unsafe_offset(i * _WORDS + 2)[] = UInt32(map.held_granules())
    map.release()

    # `reserve`: every block of a piece stays mapped until the next `fence`.
    var held = _Map(buf, _BLOCK)
    var vas = stack_allocation[_N, Int32]()
    var done = 0
    var pieces = 0
    while done < _N:
        held.fence()
        var end = done
        while end < _N and held.reserve(
            Int(ids.unsafe_offset(end)[]), ids, end, _N
        ):
            vas.unsafe_offset(end)[] = Int32(
                held.address(Int(ids.unsafe_offset(end)[]), ids, end, _N)
            )
            end += 1
        for i in range(done, end):
            var p = Pointer[UInt32, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(vas.unsafe_offset(i)[])
            )
            out_p.unsafe_offset(i * _WORDS + 3)[] = p[]
            out_p.unsafe_offset(i * _WORDS + 4)[] = p.unsafe_offset(
                _BLOCK - 1
            )[]
        if end == done:
            break
        done = end
        pieces += 1
    held.release()
    out_p.unsafe_offset(_N * _WORDS)[] = UInt32(pieces)

    var block_map = KVBlockMapping[DType.uint32]()
    for i in range(_N):
        var p = block_map.block(buf, Int(ids.unsafe_offset(i)[]), _BLOCK)
        out_p.unsafe_offset(i * _WORDS + 5)[] = p[]
        out_p.unsafe_offset(i * _WORDS + 6)[] = p.unsafe_offset(_BLOCK - 1)[]
    _ = block_map^

    var row_map = RowRunMap[DType.uint32](buf)
    for i in range(_N):
        var first = UInt64(Int(ids.unsafe_offset(i)[])) * UInt64(_BLOCK)
        var va = row_map.address(first, _ROW, _ROW)
        var p = Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=va)
        out_p.unsafe_offset(i * _WORDS + 7)[] = p[]
        out_p.unsafe_offset(i * _WORDS + 8)[] = p.unsafe_offset(_ROW - 1)[]
    row_map.release()


def check_windows() raises:
    var g = UInt64(KV_MAP_GRANULE_BYTES)
    var end = 4 * g
    var mib = g // 16
    # Inside one granule, crossing one boundary, and clamped to the end.
    var w = granule_window(mib, 2 * mib, end, 0, 4)
    assert_equal(w.first, 0)
    assert_equal(w.count, Int(g) // 4)
    assert_equal(w.granules, 1)
    w = granule_window(g - mib, g + mib, end, 0, 4)
    assert_equal(w.first, 0)
    assert_equal(w.granules, 2)
    w = granule_window(end - mib, end, end, 0, 4)
    assert_equal(w.first, 3 * g // 4)
    assert_equal(w.granules, 1)
    # A buffer 1 MiB past a boundary: its own offset 15 MiB is a boundary.
    w = granule_window(15 * mib, 16 * mib, end, UInt32(mib), 4)
    assert_equal(w.first, (15 * mib) // 4)
    assert_equal(w.granules, 1)
    assert_equal(granules_spanned(0, g, 0), 1)
    assert_equal(granules_spanned(0, g, UInt32(mib)), 2)
    # 8 KiB past a boundary: a map from g - 8 KiB would start a granule early.
    var p = UInt32(8192)
    w = granule_window(g + mib, g + 2 * mib, end, p, 4)
    assert_equal(w.first, g // 4)
    assert_equal(w.granules, 1)
    # A first byte within 64 KiB of the granule's start does pin that granule.
    w = granule_window(g - 4096, g + mib, end, p, 4)
    assert_equal(w.first, (g - 65536) // 4)
    assert_equal(w.granules, 2)
    # Before the first map the window is the bytes asked for.
    w = granule_window(mib, 2 * mib, end, KV_MAP_PHASE_UNKNOWN, 4)
    assert_equal(w.first, mib // 4)
    assert_equal(w.count, Int(mib) // 4)
    assert_equal(w.granules, 2)
    # A block past the end, in the last partly filled granule or beyond it,
    # is cut off, so the mappers refuse it.
    var short = 3 * g + 8 * mib
    w = granule_window(short - mib, short, short, 0, 4)
    assert_true(w.covers((short - mib) // 4, Int(mib) // 4))
    w = granule_window(short + mib, short + 2 * mib, short, 0, 4)
    assert_equal(w.first, 3 * g // 4)
    assert_true(not w.covers((short + mib) // 4, Int(mib) // 4))
    w = granule_window(end + mib, end + 2 * mib, end, 0, 4)
    assert_equal(w.count, 0)
    assert_true(not w.covers((end + mib) // 4, Int(mib) // 4))


def run_case(ctx: DeviceContext, skew: Int, label: String) raises:
    var total = _ELEMS + skew
    var full = ctx.enqueue_create_buffer[.uint32](total)
    var host = List(length=total, fill=UInt32(0))
    for i in range(total):
        host[i] = UInt32(i)
    ctx.enqueue_copy(full, host)

    var ids_host = List(length=_N, fill=UInt32(0))
    for i in range(_SCATTERED):
        ids_host[i] = UInt32((i * 37) % _BLOCKS)
    # A consecutive run through the block that crosses the boundary, then the
    # buffer's last blocks.
    var tail: Array[Int, 8] = [8, 9, 10, 11, 12, 125, 126, 127]
    for i in range(8):
        ids_host[_SCATTERED + i] = UInt32(tail[i])
    var ids = ctx.enqueue_create_buffer[.uint32](_N)
    ctx.enqueue_copy(ids, ids_host)
    var out_d = ctx.enqueue_create_buffer[.uint32](_OUT)

    var view = full.create_sub_buffer[DType.uint32](skew, _ELEMS)
    var kernel = ctx.compile_function[granule_kernel]()
    ctx.enqueue_function(
        kernel,
        DeferredBuffer[DType.uint32](
            unsafe_device_ptr=view.unsafe_ptr(), count=_ELEMS
        ),
        ids,
        out_d,
        grid_dim=Dim(1),
        block_dim=Dim(0x01),
    )
    var out_host = List(length=_OUT, fill=UInt32(0))
    ctx.enqueue_copy(out_host, out_d)
    ctx.synchronize()

    var mismatches = 0
    var most = 0
    for i in range(_N):
        var first = skew + Int(ids_host[i]) * _BLOCK
        var row = i * _WORDS
        most = max(most, Int(out_host[row + 2]))
        for w in [0, 3, 5, 7]:
            if Int(out_host[row + w]) != first:
                mismatches += 1
        for w in [1, 4, 6]:
            if Int(out_host[row + w]) != first + _BLOCK - 1:
                mismatches += 1
        if Int(out_host[row + 8]) != first + _ROW - 1:
            mismatches += 1
    var pieces = Int(out_host[_N * _WORDS])
    print(label, "mismatches", mismatches, "held", most, "pieces", pieces)
    assert_equal(mismatches, 0)
    assert_true(most > 0 and most <= _CAP, "the page map passed its cap")
    assert_true(pieces > 1, "the blocks must not fit one piece")
    # The copies from these lists are asynchronous; keep them past the sync.
    _ = host^
    _ = ids_host^
    _ = out_host^


def main() raises:
    check_windows()
    var ctx = DeviceContext.qaic(0)
    run_case(ctx, 0, "aligned")
    run_case(ctx, _SKEW, "skewed")
    run_case(ctx, _SMALL_SKEW, "small skew")
    print("PASS")
