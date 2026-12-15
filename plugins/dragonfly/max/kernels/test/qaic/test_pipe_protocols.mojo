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
"""Stress test of the two ring protocols with several threads on one side.

The matrix/DMA thread produces and the vector threads consume (1 -> N), or
the vector threads produce one part each and the matrix/DMA thread consumes
(N -> 1). Each thread walks its own trip, slot `trip % DEPTH`, the way the
attention kernels index their rings, and sleeps a pseudo-random while so the
threads of one side drift apart. A consumer checks every part it reads holds
its trip, and that nothing overwrote it before its release.

`QaicSlotPipe` must see no wrong value. The aggregate-total protocol of
`QaicPipelineSync` (copied here with a poll cap, so a run cannot hang the
device) is only correct while each side is kept within one trip by other
barriers; its counts are printed.
"""

from std.atomic import Atomic, Ordering
from std.testing import TestSuite, assert_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.pipeline import QaicSlotPipe
from qaic_std.sync import _relax, _syncht
from qaic_std.target import (
    hmx_thread_id,
    npu_thread_idx,
    num_hvx_threads,
)

comptime TRIPS = 2048
comptime DEPTH = 2
comptime NV = num_hvx_threads()
comptime SOLO = hmx_thread_id()
comptime CAP = 1 << 22
"""Polls before a wait gives up."""
comptime LINE = 32
"""UInt32 words per 128-byte counter."""
comptime ERR_WORDS = 4
"""Per thread: wrong values read, values overwritten while held, waits that
gave up, trips run."""


@inline(.always)
def _ld(p: Pointer[UInt32, MutUnsafeAnyOrigin], i: Int) -> UInt32:
    return Atomic[UInt32].load[ordering=.acquire](p.unsafe_offset(i))


@inline(.always)
def _st(p: Pointer[UInt32, MutUnsafeAnyOrigin], i: Int, v: UInt32):
    Atomic[UInt32].store[ordering=.relaxed](p.unsafe_offset(i), v)


@inline(.always)
def _nap(trip: Int, tid: Int):
    """Sleeps on some trips, differently per thread."""
    var h = (trip * 2654435761 + tid * 40503) & 0xFFFFFFFF
    if (h >> 9) % 8 == 0:
        for _ in range((h >> 3) % 64 + 16):
            _relax[long_pause=False]()


# The aggregate protocol, as `QaicPipelineSync`: totals P (producer dones)
# and C (consumer dones) at words 0 and LINE.


@inline(.always)
def _agg_produce_wait[
    M: Int, N: Int
](c: Pointer[UInt32, MutUnsafeAnyOrigin]) -> Bool:
    var produced = _ld(c, 0)
    var polls = 0
    while produced // UInt32(M) - _ld(c, LINE) // UInt32(N) >= UInt32(DEPTH):
        polls += 1
        if polls >= CAP:
            return False
        _relax[long_pause=False]()
    return True


@inline(.always)
def _agg_consume_wait[
    M: Int, N: Int
](c: Pointer[UInt32, MutUnsafeAnyOrigin]) -> Bool:
    var consumed = _ld(c, LINE)
    var polls = 0
    while _ld(c, 0) // UInt32(M) <= consumed // UInt32(N):
        polls += 1
        if polls >= CAP:
            return False
        _relax[long_pause=False]()
    return True


@inline(.always)
def _agg_done(c: Pointer[UInt32, MutUnsafeAnyOrigin], word: Int):
    _syncht()
    _ = Atomic[UInt32].fetch_add[ordering=.release](c.unsafe_offset(word), 1)


def one_to_many[
    SLOT: Bool
](
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    ctr: Pointer[UInt8, MutUnsafeAnyOrigin],
    errs: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """The solo thread fills each slot; every vector thread reads it."""
    var tid = npu_thread_idx()
    var c = ctr.unsafe_bitcast[UInt32]()
    var pipe = QaicSlotPipe[DEPTH, 1, NV, CAP].over(ctr)
    var wrong: UInt32 = 0
    var torn: UInt32 = 0
    var gave_up: UInt32 = 0
    var trips: UInt32 = 0
    if tid == SOLO:
        var p = pipe.producer()
        for n in range(TRIPS):
            var ok: Bool
            comptime if SLOT:
                ok = p.wait() < UInt32(DEPTH)
            else:
                ok = _agg_produce_wait[1, NV](c)
            if not ok:
                gave_up += 1
                break
            _st(data, n % DEPTH, UInt32(n + 1))
            comptime if SLOT:
                p.done()
            else:
                _agg_done(c, 0)
            trips += 1
    elif tid < NV:
        var q = pipe.consumer()
        for n in range(TRIPS):
            var ok: Bool
            comptime if SLOT:
                ok = q.wait() < UInt32(DEPTH)
            else:
                ok = _agg_consume_wait[1, NV](c)
            if not ok:
                gave_up += 1
                break
            if _ld(data, n % DEPTH) != UInt32(n + 1):
                wrong += 1
            _nap(n, tid)
            if _ld(data, n % DEPTH) != UInt32(n + 1):
                torn += 1
            comptime if SLOT:
                q.done()
            else:
                _agg_done(c, LINE)
            trips += 1
    _st(errs, tid * ERR_WORDS + 0, wrong)
    _st(errs, tid * ERR_WORDS + 1, torn)
    _st(errs, tid * ERR_WORDS + 2, gave_up)
    _st(errs, tid * ERR_WORDS + 3, trips)


def many_to_one[
    SLOT: Bool
](
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    ctr: Pointer[UInt8, MutUnsafeAnyOrigin],
    errs: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Every vector thread fills its part of each slot; the solo thread
    reads the whole slot."""
    var tid = npu_thread_idx()
    var c = ctr.unsafe_bitcast[UInt32]()
    var pipe = QaicSlotPipe[DEPTH, NV, 1, CAP].over(ctr)
    var wrong: UInt32 = 0
    var torn: UInt32 = 0
    var gave_up: UInt32 = 0
    var trips: UInt32 = 0
    if tid < NV:
        var p = pipe.producer()
        for n in range(TRIPS):
            var ok: Bool
            comptime if SLOT:
                ok = p.wait() < UInt32(DEPTH)
            else:
                ok = _agg_produce_wait[NV, 1](c)
            if not ok:
                gave_up += 1
                break
            _nap(n, tid)
            _st(data, (n % DEPTH) * NV + tid, UInt32(n + 1))
            comptime if SLOT:
                p.done()
            else:
                _agg_done(c, 0)
            trips += 1
    elif tid == SOLO:
        var q = pipe.consumer()
        for n in range(TRIPS):
            var ok: Bool
            comptime if SLOT:
                ok = q.wait() < UInt32(DEPTH)
            else:
                ok = _agg_consume_wait[NV, 1](c)
            if not ok:
                gave_up += 1
                break
            for j in range(NV):
                if _ld(data, (n % DEPTH) * NV + j) != UInt32(n + 1):
                    wrong += 1
            comptime if SLOT:
                q.done()
            else:
                _agg_done(c, LINE)
            trips += 1
    _st(errs, tid * ERR_WORDS + 0, wrong)
    _st(errs, tid * ERR_WORDS + 1, torn)
    _st(errs, tid * ERR_WORDS + 2, gave_up)
    _st(errs, tid * ERR_WORDS + 3, trips)


def run[
    MANY: Bool, SLOT: Bool
](name: StaticString) raises -> Tuple[Int, Int, Int]:
    """Runs one kernel; returns (wrong + overwritten values, waits that gave
    up, trips run) over every thread."""
    comptime NT = SOLO + 1
    with DeviceContext.qaic() as ctx:
        var data = ctx.enqueue_create_buffer[DType.uint32](DEPTH * NV)
        var ctr = ctx.enqueue_create_buffer[DType.uint8](2 * DEPTH * 128)
        var errs = ctx.enqueue_create_buffer[DType.uint32](NT * ERR_WORDS)
        data.enqueue_fill(0)
        ctr.enqueue_fill(0)
        errs.enqueue_fill(0)
        var d = data.unsafe_ptr().as_unsafe_any_origin()
        var c = ctr.unsafe_ptr().as_unsafe_any_origin()
        var e = errs.unsafe_ptr().as_unsafe_any_origin()
        comptime if MANY:
            var f = ctx.compile_function[many_to_one[SLOT]]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                f,
                d,
                c,
                e,
            )
        else:
            var f = ctx.compile_function[one_to_many[SLOT]]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                f,
                d,
                c,
                e,
            )
        var h = ctx.enqueue_create_host_buffer[DType.uint32](NT * ERR_WORDS)
        ctx.enqueue_copy(h, errs)
        ctx.synchronize()
        _ = data^
        _ = ctr^
        var bad = 0
        var gave_up = 0
        var trips = 0
        for t in range(NT):
            bad += Int(h[t * ERR_WORDS + 0]) + Int(h[t * ERR_WORDS + 1])
            gave_up += Int(h[t * ERR_WORDS + 2])
            trips += Int(h[t * ERR_WORDS + 3])
            print(
                name,
                "thread",
                t,
                "wrong",
                h[t * ERR_WORDS + 0],
                "overwritten",
                h[t * ERR_WORDS + 1],
                "gave up",
                h[t * ERR_WORDS + 2],
                "trips",
                h[t * ERR_WORDS + 3],
            )
        return (bad, gave_up, trips)


def test_slot_pipe_one_to_many() raises:
    var r = run[False, True]("slot 1->N")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)
    assert_equal(r[2], (NV + 1) * TRIPS)


def test_slot_pipe_many_to_one() raises:
    var r = run[True, True]("slot N->1")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)
    assert_equal(r[2], (NV + 1) * TRIPS)


def test_aggregate_pipe_one_to_many() raises:
    var r = run[False, False]("aggregate 1->N")
    assert_equal(r[1], 0)
    print("aggregate 1->N: wrong or overwritten values:", r[0])


def test_aggregate_pipe_many_to_one() raises:
    var r = run[True, False]("aggregate N->1")
    assert_equal(r[1], 0)
    print("aggregate N->1: wrong or overwritten values:", r[0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
