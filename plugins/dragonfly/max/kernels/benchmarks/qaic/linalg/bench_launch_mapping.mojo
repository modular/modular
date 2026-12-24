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
"""What a launch costs as a function of the buffers it maps.

Every explicit-descriptor launch (`qaic_enqueue_jit_function_async`, the path
the fused decode kernels take) maps each pointer argument's range before the
kernel runs. This launches an empty kernel back to back on every core with 4
or 32 pointer arguments, each mapping the same number of bytes of one large
buffer, and reports the host wall time per launch once the queue has filled,
which beyond each kernel's fixed spin is the launch's own device cost. Consecutive launches
map different ranges (eight disjoint offsets in turn), as a model's
launches of successive layers do. One case maps the ranges with
`QAIC_DEV_BUF_RESIDENT_KEEP` (mapped once and kept) instead of per command
buffer, and one launches an empty kernel padded with a large untaken branch,
to separate the kernel's code size from what it maps. The 96- and
128-argument cases size how many arguments one launch can carry. The
later cases
map whole buffers of their own, four of 256 MB or 96 of 1 MB, cycling
through two to six sets, as a layer launch maps its own weight tensors.

A launch's preparation can overlap the kernel before it, which the
back-to-back cases hide, so the `sync each` cases wait for every launch.
The layer-like cases launch 128 arguments, a few large buffers (expert
weights) and 1 MB ones, cycling through sets of buffers of their own: the
large ones whole, declared `QAIC_DEV_BUF_DEFERRED_MAP`, or split so each
core maps only its sixteenth.

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/linalg:bench_launch_mapping
"""

from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAicBufferDescriptor,
    QAicJitFunction,
    QAicJitScalarArg,
    qaic_enqueue_jit_function_async,
    qaic_get_jit_buffer,
    qaic_load_jit_function,
)

from builtin_kernels.qaic.qshmem_allreduce import _ar_desc
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, read_cycle_counter
from qaic_max.target import NPU_ALL_THREADS, compile_info_npu

comptime LAUNCHES: Int = 100
comptime BUF_BYTES: Int = 512 << 20
comptime DISTINCT_BYTES: Int = 256 << 20
comptime SPIN_CYCLES: UInt64 = 330000
"""Each kernel's busy time, in cycles: longer than the host takes to
enqueue a launch, so the queue stays full and the time per launch beyond
the spin is the device's own cost of starting and ending a launch."""


@always_inline
def _spin():
    var t0 = read_cycle_counter()
    while read_cycle_counter() - t0 < SPIN_CYCLES:
        pass


@inline(.never)
def _empty4(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    _spin()


@inline(.never)
def _bloated4(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """An empty kernel padded with a large branch the launch never takes
    (`p0` is never null), to separate code size from mapped bytes."""
    _spin()
    if Int(p0) == 0:
        var acc = SIMD[DType.float16, 64](0)
        comptime for i in range(1500):
            acc = acc * p1.unsafe_bitcast[Float16]().unsafe_load[width=64](
                i * 64
            ) + SIMD[DType.float16, 64](Float16(i))
        p2.unsafe_bitcast[Float16]().unsafe_store[width=64](0, acc)


@inline(.never)
def _empty4s22(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
    s0: Int,
    s1: Int,
    s2: Int,
    s3: Int,
    s4: Int,
    s5: Int,
    s6: Int,
    s7: Int,
    s8: Int,
    s9: Int,
    s10: Int,
    s11: Int,
    s12: Int,
    s13: Int,
    s14: Int,
    s15: Int,
    s16: Int,
    s17: Int,
    s18: Int,
    s19: Int,
    s20: Int,
    s21: Int,
):
    _spin()


@inline(.never)
def _empty96(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
    p4: Pointer[UInt8, MutUnsafeAnyOrigin],
    p5: Pointer[UInt8, MutUnsafeAnyOrigin],
    p6: Pointer[UInt8, MutUnsafeAnyOrigin],
    p7: Pointer[UInt8, MutUnsafeAnyOrigin],
    p8: Pointer[UInt8, MutUnsafeAnyOrigin],
    p9: Pointer[UInt8, MutUnsafeAnyOrigin],
    p10: Pointer[UInt8, MutUnsafeAnyOrigin],
    p11: Pointer[UInt8, MutUnsafeAnyOrigin],
    p12: Pointer[UInt8, MutUnsafeAnyOrigin],
    p13: Pointer[UInt8, MutUnsafeAnyOrigin],
    p14: Pointer[UInt8, MutUnsafeAnyOrigin],
    p15: Pointer[UInt8, MutUnsafeAnyOrigin],
    p16: Pointer[UInt8, MutUnsafeAnyOrigin],
    p17: Pointer[UInt8, MutUnsafeAnyOrigin],
    p18: Pointer[UInt8, MutUnsafeAnyOrigin],
    p19: Pointer[UInt8, MutUnsafeAnyOrigin],
    p20: Pointer[UInt8, MutUnsafeAnyOrigin],
    p21: Pointer[UInt8, MutUnsafeAnyOrigin],
    p22: Pointer[UInt8, MutUnsafeAnyOrigin],
    p23: Pointer[UInt8, MutUnsafeAnyOrigin],
    p24: Pointer[UInt8, MutUnsafeAnyOrigin],
    p25: Pointer[UInt8, MutUnsafeAnyOrigin],
    p26: Pointer[UInt8, MutUnsafeAnyOrigin],
    p27: Pointer[UInt8, MutUnsafeAnyOrigin],
    p28: Pointer[UInt8, MutUnsafeAnyOrigin],
    p29: Pointer[UInt8, MutUnsafeAnyOrigin],
    p30: Pointer[UInt8, MutUnsafeAnyOrigin],
    p31: Pointer[UInt8, MutUnsafeAnyOrigin],
    p32: Pointer[UInt8, MutUnsafeAnyOrigin],
    p33: Pointer[UInt8, MutUnsafeAnyOrigin],
    p34: Pointer[UInt8, MutUnsafeAnyOrigin],
    p35: Pointer[UInt8, MutUnsafeAnyOrigin],
    p36: Pointer[UInt8, MutUnsafeAnyOrigin],
    p37: Pointer[UInt8, MutUnsafeAnyOrigin],
    p38: Pointer[UInt8, MutUnsafeAnyOrigin],
    p39: Pointer[UInt8, MutUnsafeAnyOrigin],
    p40: Pointer[UInt8, MutUnsafeAnyOrigin],
    p41: Pointer[UInt8, MutUnsafeAnyOrigin],
    p42: Pointer[UInt8, MutUnsafeAnyOrigin],
    p43: Pointer[UInt8, MutUnsafeAnyOrigin],
    p44: Pointer[UInt8, MutUnsafeAnyOrigin],
    p45: Pointer[UInt8, MutUnsafeAnyOrigin],
    p46: Pointer[UInt8, MutUnsafeAnyOrigin],
    p47: Pointer[UInt8, MutUnsafeAnyOrigin],
    p48: Pointer[UInt8, MutUnsafeAnyOrigin],
    p49: Pointer[UInt8, MutUnsafeAnyOrigin],
    p50: Pointer[UInt8, MutUnsafeAnyOrigin],
    p51: Pointer[UInt8, MutUnsafeAnyOrigin],
    p52: Pointer[UInt8, MutUnsafeAnyOrigin],
    p53: Pointer[UInt8, MutUnsafeAnyOrigin],
    p54: Pointer[UInt8, MutUnsafeAnyOrigin],
    p55: Pointer[UInt8, MutUnsafeAnyOrigin],
    p56: Pointer[UInt8, MutUnsafeAnyOrigin],
    p57: Pointer[UInt8, MutUnsafeAnyOrigin],
    p58: Pointer[UInt8, MutUnsafeAnyOrigin],
    p59: Pointer[UInt8, MutUnsafeAnyOrigin],
    p60: Pointer[UInt8, MutUnsafeAnyOrigin],
    p61: Pointer[UInt8, MutUnsafeAnyOrigin],
    p62: Pointer[UInt8, MutUnsafeAnyOrigin],
    p63: Pointer[UInt8, MutUnsafeAnyOrigin],
    p64: Pointer[UInt8, MutUnsafeAnyOrigin],
    p65: Pointer[UInt8, MutUnsafeAnyOrigin],
    p66: Pointer[UInt8, MutUnsafeAnyOrigin],
    p67: Pointer[UInt8, MutUnsafeAnyOrigin],
    p68: Pointer[UInt8, MutUnsafeAnyOrigin],
    p69: Pointer[UInt8, MutUnsafeAnyOrigin],
    p70: Pointer[UInt8, MutUnsafeAnyOrigin],
    p71: Pointer[UInt8, MutUnsafeAnyOrigin],
    p72: Pointer[UInt8, MutUnsafeAnyOrigin],
    p73: Pointer[UInt8, MutUnsafeAnyOrigin],
    p74: Pointer[UInt8, MutUnsafeAnyOrigin],
    p75: Pointer[UInt8, MutUnsafeAnyOrigin],
    p76: Pointer[UInt8, MutUnsafeAnyOrigin],
    p77: Pointer[UInt8, MutUnsafeAnyOrigin],
    p78: Pointer[UInt8, MutUnsafeAnyOrigin],
    p79: Pointer[UInt8, MutUnsafeAnyOrigin],
    p80: Pointer[UInt8, MutUnsafeAnyOrigin],
    p81: Pointer[UInt8, MutUnsafeAnyOrigin],
    p82: Pointer[UInt8, MutUnsafeAnyOrigin],
    p83: Pointer[UInt8, MutUnsafeAnyOrigin],
    p84: Pointer[UInt8, MutUnsafeAnyOrigin],
    p85: Pointer[UInt8, MutUnsafeAnyOrigin],
    p86: Pointer[UInt8, MutUnsafeAnyOrigin],
    p87: Pointer[UInt8, MutUnsafeAnyOrigin],
    p88: Pointer[UInt8, MutUnsafeAnyOrigin],
    p89: Pointer[UInt8, MutUnsafeAnyOrigin],
    p90: Pointer[UInt8, MutUnsafeAnyOrigin],
    p91: Pointer[UInt8, MutUnsafeAnyOrigin],
    p92: Pointer[UInt8, MutUnsafeAnyOrigin],
    p93: Pointer[UInt8, MutUnsafeAnyOrigin],
    p94: Pointer[UInt8, MutUnsafeAnyOrigin],
    p95: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    _spin()


@inline(.never)
def _empty128(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
    p4: Pointer[UInt8, MutUnsafeAnyOrigin],
    p5: Pointer[UInt8, MutUnsafeAnyOrigin],
    p6: Pointer[UInt8, MutUnsafeAnyOrigin],
    p7: Pointer[UInt8, MutUnsafeAnyOrigin],
    p8: Pointer[UInt8, MutUnsafeAnyOrigin],
    p9: Pointer[UInt8, MutUnsafeAnyOrigin],
    p10: Pointer[UInt8, MutUnsafeAnyOrigin],
    p11: Pointer[UInt8, MutUnsafeAnyOrigin],
    p12: Pointer[UInt8, MutUnsafeAnyOrigin],
    p13: Pointer[UInt8, MutUnsafeAnyOrigin],
    p14: Pointer[UInt8, MutUnsafeAnyOrigin],
    p15: Pointer[UInt8, MutUnsafeAnyOrigin],
    p16: Pointer[UInt8, MutUnsafeAnyOrigin],
    p17: Pointer[UInt8, MutUnsafeAnyOrigin],
    p18: Pointer[UInt8, MutUnsafeAnyOrigin],
    p19: Pointer[UInt8, MutUnsafeAnyOrigin],
    p20: Pointer[UInt8, MutUnsafeAnyOrigin],
    p21: Pointer[UInt8, MutUnsafeAnyOrigin],
    p22: Pointer[UInt8, MutUnsafeAnyOrigin],
    p23: Pointer[UInt8, MutUnsafeAnyOrigin],
    p24: Pointer[UInt8, MutUnsafeAnyOrigin],
    p25: Pointer[UInt8, MutUnsafeAnyOrigin],
    p26: Pointer[UInt8, MutUnsafeAnyOrigin],
    p27: Pointer[UInt8, MutUnsafeAnyOrigin],
    p28: Pointer[UInt8, MutUnsafeAnyOrigin],
    p29: Pointer[UInt8, MutUnsafeAnyOrigin],
    p30: Pointer[UInt8, MutUnsafeAnyOrigin],
    p31: Pointer[UInt8, MutUnsafeAnyOrigin],
    p32: Pointer[UInt8, MutUnsafeAnyOrigin],
    p33: Pointer[UInt8, MutUnsafeAnyOrigin],
    p34: Pointer[UInt8, MutUnsafeAnyOrigin],
    p35: Pointer[UInt8, MutUnsafeAnyOrigin],
    p36: Pointer[UInt8, MutUnsafeAnyOrigin],
    p37: Pointer[UInt8, MutUnsafeAnyOrigin],
    p38: Pointer[UInt8, MutUnsafeAnyOrigin],
    p39: Pointer[UInt8, MutUnsafeAnyOrigin],
    p40: Pointer[UInt8, MutUnsafeAnyOrigin],
    p41: Pointer[UInt8, MutUnsafeAnyOrigin],
    p42: Pointer[UInt8, MutUnsafeAnyOrigin],
    p43: Pointer[UInt8, MutUnsafeAnyOrigin],
    p44: Pointer[UInt8, MutUnsafeAnyOrigin],
    p45: Pointer[UInt8, MutUnsafeAnyOrigin],
    p46: Pointer[UInt8, MutUnsafeAnyOrigin],
    p47: Pointer[UInt8, MutUnsafeAnyOrigin],
    p48: Pointer[UInt8, MutUnsafeAnyOrigin],
    p49: Pointer[UInt8, MutUnsafeAnyOrigin],
    p50: Pointer[UInt8, MutUnsafeAnyOrigin],
    p51: Pointer[UInt8, MutUnsafeAnyOrigin],
    p52: Pointer[UInt8, MutUnsafeAnyOrigin],
    p53: Pointer[UInt8, MutUnsafeAnyOrigin],
    p54: Pointer[UInt8, MutUnsafeAnyOrigin],
    p55: Pointer[UInt8, MutUnsafeAnyOrigin],
    p56: Pointer[UInt8, MutUnsafeAnyOrigin],
    p57: Pointer[UInt8, MutUnsafeAnyOrigin],
    p58: Pointer[UInt8, MutUnsafeAnyOrigin],
    p59: Pointer[UInt8, MutUnsafeAnyOrigin],
    p60: Pointer[UInt8, MutUnsafeAnyOrigin],
    p61: Pointer[UInt8, MutUnsafeAnyOrigin],
    p62: Pointer[UInt8, MutUnsafeAnyOrigin],
    p63: Pointer[UInt8, MutUnsafeAnyOrigin],
    p64: Pointer[UInt8, MutUnsafeAnyOrigin],
    p65: Pointer[UInt8, MutUnsafeAnyOrigin],
    p66: Pointer[UInt8, MutUnsafeAnyOrigin],
    p67: Pointer[UInt8, MutUnsafeAnyOrigin],
    p68: Pointer[UInt8, MutUnsafeAnyOrigin],
    p69: Pointer[UInt8, MutUnsafeAnyOrigin],
    p70: Pointer[UInt8, MutUnsafeAnyOrigin],
    p71: Pointer[UInt8, MutUnsafeAnyOrigin],
    p72: Pointer[UInt8, MutUnsafeAnyOrigin],
    p73: Pointer[UInt8, MutUnsafeAnyOrigin],
    p74: Pointer[UInt8, MutUnsafeAnyOrigin],
    p75: Pointer[UInt8, MutUnsafeAnyOrigin],
    p76: Pointer[UInt8, MutUnsafeAnyOrigin],
    p77: Pointer[UInt8, MutUnsafeAnyOrigin],
    p78: Pointer[UInt8, MutUnsafeAnyOrigin],
    p79: Pointer[UInt8, MutUnsafeAnyOrigin],
    p80: Pointer[UInt8, MutUnsafeAnyOrigin],
    p81: Pointer[UInt8, MutUnsafeAnyOrigin],
    p82: Pointer[UInt8, MutUnsafeAnyOrigin],
    p83: Pointer[UInt8, MutUnsafeAnyOrigin],
    p84: Pointer[UInt8, MutUnsafeAnyOrigin],
    p85: Pointer[UInt8, MutUnsafeAnyOrigin],
    p86: Pointer[UInt8, MutUnsafeAnyOrigin],
    p87: Pointer[UInt8, MutUnsafeAnyOrigin],
    p88: Pointer[UInt8, MutUnsafeAnyOrigin],
    p89: Pointer[UInt8, MutUnsafeAnyOrigin],
    p90: Pointer[UInt8, MutUnsafeAnyOrigin],
    p91: Pointer[UInt8, MutUnsafeAnyOrigin],
    p92: Pointer[UInt8, MutUnsafeAnyOrigin],
    p93: Pointer[UInt8, MutUnsafeAnyOrigin],
    p94: Pointer[UInt8, MutUnsafeAnyOrigin],
    p95: Pointer[UInt8, MutUnsafeAnyOrigin],
    p96: Pointer[UInt8, MutUnsafeAnyOrigin],
    p97: Pointer[UInt8, MutUnsafeAnyOrigin],
    p98: Pointer[UInt8, MutUnsafeAnyOrigin],
    p99: Pointer[UInt8, MutUnsafeAnyOrigin],
    p100: Pointer[UInt8, MutUnsafeAnyOrigin],
    p101: Pointer[UInt8, MutUnsafeAnyOrigin],
    p102: Pointer[UInt8, MutUnsafeAnyOrigin],
    p103: Pointer[UInt8, MutUnsafeAnyOrigin],
    p104: Pointer[UInt8, MutUnsafeAnyOrigin],
    p105: Pointer[UInt8, MutUnsafeAnyOrigin],
    p106: Pointer[UInt8, MutUnsafeAnyOrigin],
    p107: Pointer[UInt8, MutUnsafeAnyOrigin],
    p108: Pointer[UInt8, MutUnsafeAnyOrigin],
    p109: Pointer[UInt8, MutUnsafeAnyOrigin],
    p110: Pointer[UInt8, MutUnsafeAnyOrigin],
    p111: Pointer[UInt8, MutUnsafeAnyOrigin],
    p112: Pointer[UInt8, MutUnsafeAnyOrigin],
    p113: Pointer[UInt8, MutUnsafeAnyOrigin],
    p114: Pointer[UInt8, MutUnsafeAnyOrigin],
    p115: Pointer[UInt8, MutUnsafeAnyOrigin],
    p116: Pointer[UInt8, MutUnsafeAnyOrigin],
    p117: Pointer[UInt8, MutUnsafeAnyOrigin],
    p118: Pointer[UInt8, MutUnsafeAnyOrigin],
    p119: Pointer[UInt8, MutUnsafeAnyOrigin],
    p120: Pointer[UInt8, MutUnsafeAnyOrigin],
    p121: Pointer[UInt8, MutUnsafeAnyOrigin],
    p122: Pointer[UInt8, MutUnsafeAnyOrigin],
    p123: Pointer[UInt8, MutUnsafeAnyOrigin],
    p124: Pointer[UInt8, MutUnsafeAnyOrigin],
    p125: Pointer[UInt8, MutUnsafeAnyOrigin],
    p126: Pointer[UInt8, MutUnsafeAnyOrigin],
    p127: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    _spin()


@inline(.never)
def _empty32(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
    p4: Pointer[UInt8, MutUnsafeAnyOrigin],
    p5: Pointer[UInt8, MutUnsafeAnyOrigin],
    p6: Pointer[UInt8, MutUnsafeAnyOrigin],
    p7: Pointer[UInt8, MutUnsafeAnyOrigin],
    p8: Pointer[UInt8, MutUnsafeAnyOrigin],
    p9: Pointer[UInt8, MutUnsafeAnyOrigin],
    p10: Pointer[UInt8, MutUnsafeAnyOrigin],
    p11: Pointer[UInt8, MutUnsafeAnyOrigin],
    p12: Pointer[UInt8, MutUnsafeAnyOrigin],
    p13: Pointer[UInt8, MutUnsafeAnyOrigin],
    p14: Pointer[UInt8, MutUnsafeAnyOrigin],
    p15: Pointer[UInt8, MutUnsafeAnyOrigin],
    p16: Pointer[UInt8, MutUnsafeAnyOrigin],
    p17: Pointer[UInt8, MutUnsafeAnyOrigin],
    p18: Pointer[UInt8, MutUnsafeAnyOrigin],
    p19: Pointer[UInt8, MutUnsafeAnyOrigin],
    p20: Pointer[UInt8, MutUnsafeAnyOrigin],
    p21: Pointer[UInt8, MutUnsafeAnyOrigin],
    p22: Pointer[UInt8, MutUnsafeAnyOrigin],
    p23: Pointer[UInt8, MutUnsafeAnyOrigin],
    p24: Pointer[UInt8, MutUnsafeAnyOrigin],
    p25: Pointer[UInt8, MutUnsafeAnyOrigin],
    p26: Pointer[UInt8, MutUnsafeAnyOrigin],
    p27: Pointer[UInt8, MutUnsafeAnyOrigin],
    p28: Pointer[UInt8, MutUnsafeAnyOrigin],
    p29: Pointer[UInt8, MutUnsafeAnyOrigin],
    p30: Pointer[UInt8, MutUnsafeAnyOrigin],
    p31: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    _spin()


def _per_launch_us(
    ctx: DeviceContext,
    func: QAicJitFunction,
    n_args: Int,
    base: Pointer[NoneType, MutUnsafeAnyOrigin],
    bytes_each: Int,
    residency: UInt32,
) raises -> Float64:
    var b = qaic_get_jit_buffer(ctx, base)
    var per = n_args * DRAGONFLY_NUM_CORES
    var descs = List(
        length=8 * per, fill=QAicBufferDescriptor(b[0], 0, 0, 0, 0, 0)
    )
    for r in range(8):
        var off = b[1] + UInt64((r * bytes_each) % (BUF_BYTES - bytes_each + 1))
        for core in range(DRAGONFLY_NUM_CORES):
            for i in range(n_args):
                descs[r * per + core * n_args + i] = _ar_desc(
                    b[0], off, UInt64(bytes_each), residency
                )
    var best = Float64(1e30)
    for _ in range(3):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for l in range(LAUNCHES):
            qaic_enqueue_jit_function_async(
                ctx,
                func,
                descs.unsafe_ptr().unsafe_offset((l % 8) * per),
                UInt32(n_args),
                UInt32(DRAGONFLY_NUM_CORES),
                UInt32(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1000.0 / Float64(LAUNCHES)
        )
        best = min(best, us)
    return best


def _per_launch_distinct_us(
    ctx: DeviceContext,
    func: QAicJitFunction,
    bases: List[Pointer[NoneType, MutUnsafeAnyOrigin]],
    sets: Int,
    n_args: Int = 4,
    sync_each: Bool = False,
) raises -> Float64:
    """`_per_launch_us` with `n_args` arguments each mapping one whole
    buffer of its own, the launches cycling through `sets` sets of buffers,
    as successive layers map their own weight buffers. With `sync_each`
    the host waits for every launch, so no launch's preparation overlaps
    the kernel before it."""
    var per = n_args * DRAGONFLY_NUM_CORES
    var descs = List(
        length=sets * per,
        fill=QAicBufferDescriptor(
            qaic_get_jit_buffer(ctx, bases[0])[0], 0, 0, 0, 0, 0
        ),
    )
    for r in range(sets):
        for i in range(n_args):
            var b = qaic_get_jit_buffer(ctx, bases[r * n_args + i])
            for core in range(DRAGONFLY_NUM_CORES):
                descs[r * per + core * n_args + i] = _ar_desc(
                    b[0], b[1], b[2] - b[1], QAIC_DEV_BUF_RESIDENT_CMD_BUF
                )
    var best = Float64(1e30)
    for _ in range(3):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for l in range(LAUNCHES):
            qaic_enqueue_jit_function_async(
                ctx,
                func,
                descs.unsafe_ptr().unsafe_offset((l % sets) * per),
                UInt32(n_args),
                UInt32(DRAGONFLY_NUM_CORES),
                UInt32(NPU_ALL_THREADS),
            )
            if sync_each:
                ctx.synchronize()
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1000.0 / Float64(LAUNCHES)
        )
        best = min(best, us)
    return best


def _layerlike_us(
    ctx: DeviceContext,
    func: QAicJitFunction,
    big: List[Pointer[NoneType, MutUnsafeAnyOrigin]],
    small: List[Pointer[NoneType, MutUnsafeAnyOrigin]],
    sets: Int,
    n_big: Int,
    big_bytes: Int,
    deferred: Bool = False,
    per_core: Bool = False,
) raises -> Float64:
    """Pipelined launches of a 128-argument kernel whose first `n_big`
    arguments map `big_bytes` of a buffer of their own and the rest 1 MB
    buffers, cycling through `sets` sets, as the layer-group launches map
    three layers' expert weights. With `deferred` the big arguments are
    `QAIC_DEV_BUF_DEFERRED_MAP`: the launch does not map them, a kernel
    would map what it reads with `qshim_mmap`. With `per_core` each core
    maps only its sixteenth of each big argument, as a layout that kept a
    core's tiles of every expert together would let it."""
    comptime n_args = 128
    var per = n_args * DRAGONFLY_NUM_CORES
    var descs = List(
        length=sets * per,
        fill=QAicBufferDescriptor(
            qaic_get_jit_buffer(ctx, small[0])[0], 0, 0, 0, 0, 0
        ),
    )
    for r in range(sets):
        for i in range(n_args):
            var b = qaic_get_jit_buffer(
                ctx,
                big[r * n_big + i] if i
                < n_big else small[r * (n_args - n_big) + i - n_big],
            )
            var length = UInt64(big_bytes) if i < n_big else b[2] - b[1]
            var d = _ar_desc(b[0], b[1], length, QAIC_DEV_BUF_RESIDENT_CMD_BUF)
            if deferred and i < n_big:
                d.map_rule = QAIC_DEV_BUF_DEFERRED_MAP
            for core in range(DRAGONFLY_NUM_CORES):
                if per_core and i < n_big:
                    var slice = UInt64(big_bytes // DRAGONFLY_NUM_CORES)
                    d.offset = b[1] + UInt64(core) * slice
                    d.length = slice
                descs[r * per + core * n_args + i] = d
    var best = Float64(1e30)
    for _ in range(3):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for l in range(LAUNCHES):
            qaic_enqueue_jit_function_async(
                ctx,
                func,
                descs.unsafe_ptr().unsafe_offset((l % sets) * per),
                UInt32(n_args),
                UInt32(DRAGONFLY_NUM_CORES),
                UInt32(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1000.0 / Float64(LAUNCHES)
        )
        best = min(best, us)
    return best


def _per_launch_alternating_us(
    ctx: DeviceContext,
    fa: QAicJitFunction,
    fb: QAicJitFunction,
    base: Pointer[NoneType, MutUnsafeAnyOrigin],
) raises -> Float64:
    """`_per_launch_us` with launches alternating between two four-argument
    kernels, as a decode step alternates layer and small-op kernels."""
    var b = qaic_get_jit_buffer(ctx, base)
    var per = 4 * DRAGONFLY_NUM_CORES
    var descs = List(
        length=per,
        fill=_ar_desc(
            b[0], b[1], UInt64(1 << 20), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    var best = Float64(1e30)
    for _ in range(3):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for l in range(LAUNCHES):
            qaic_enqueue_jit_function_async(
                ctx,
                fa if l % 2 == 0 else fb,
                descs.unsafe_ptr(),
                UInt32(4),
                UInt32(DRAGONFLY_NUM_CORES),
                UInt32(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1000.0 / Float64(LAUNCHES)
        )
        best = min(best, us)
    return best


def _per_launch_scalars_us(
    ctx: DeviceContext,
    func: QAicJitFunction,
    base: Pointer[NoneType, MutUnsafeAnyOrigin],
    bytes_each: Int,
) raises -> Float64:
    """`_per_launch_us` for `_empty4s22`: four buffers and 22 inline Int
    scalars, as the whole-layer kernel passes its scalars."""
    comptime n_args = 26
    var b = qaic_get_jit_buffer(ctx, base)
    var values = List(length=22, fill_with=lambda (i: Int) -> Int: i + 1)
    var scalars = List(length=n_args, fill=QAicJitScalarArg(0, 0))
    for i in range(22):
        scalars[4 + i] = QAicJitScalarArg(
            UInt64(Int(values.unsafe_ptr().unsafe_offset(i))), UInt32(8)
        )
    var per = n_args * DRAGONFLY_NUM_CORES
    var descs = List(
        length=8 * per, fill=QAicBufferDescriptor(b[0], 0, 0, 0, 0, 0)
    )
    for r in range(8):
        var off = b[1] + UInt64((r * bytes_each) % (BUF_BYTES - bytes_each + 1))
        for core in range(DRAGONFLY_NUM_CORES):
            for i in range(n_args):
                descs[r * per + core * n_args + i] = _ar_desc(
                    b[0],
                    off,
                    UInt64(bytes_each) if i < 4 else UInt64(0),
                    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                )
    var best = Float64(1e30)
    for _ in range(3):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for l in range(LAUNCHES):
            qaic_enqueue_jit_function_async(
                ctx,
                func,
                descs.unsafe_ptr().unsafe_offset((l % 8) * per),
                scalars.unsafe_ptr(),
                UInt32(n_args),
                UInt32(DRAGONFLY_NUM_CORES),
                UInt32(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1000.0 / Float64(LAUNCHES)
        )
        best = min(best, us)
    # scalars holds values' addresses as untracked integers.
    _ = values^
    return best


def main() raises:
    with DeviceContext.qaic() as ctx:
        var buf = ctx.enqueue_create_buffer[.uint8](BUF_BYTES)
        ctx.synchronize()
        var base = (
            buf.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin()
        )
        var e4 = compile_info_npu[_empty4]()
        var f4 = qaic_load_jit_function(
            ctx,
            e4.function_name,
            e4.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(e4.asm.byte_length()),
        )
        var e32 = compile_info_npu[_empty32]()
        var f32 = qaic_load_jit_function(
            ctx,
            e32.function_name,
            e32.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(e32.asm.byte_length()),
        )
        var eb = compile_info_npu[_bloated4]()
        var fb = qaic_load_jit_function(
            ctx,
            eb.function_name,
            eb.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(eb.asm.byte_length()),
        )
        print(
            "elf bytes: empty4",
            e4.asm.byte_length(),
            "empty32",
            e32.asm.byte_length(),
            "bloated4",
            eb.asm.byte_length(),
        )
        print(
            "args bytes_each total_MB residency us_per_launch (spin",
            Float64(Int(SPIN_CYCLES)) / 1100.0,
            "us, PCYCLE cycles converted to us)",
        )
        var sizes: List[Int] = [4096, 1 << 20, 16 << 20, 64 << 20, 128 << 20]
        for s in sizes:
            print(
                4,
                s,
                Float64(4 * s) / 1e6,
                "cmd_buf",
                _per_launch_us(
                    ctx, f4, 4, base, s, QAIC_DEV_BUF_RESIDENT_CMD_BUF
                ),
            )
        var sizes32: List[Int] = [4096, 1 << 20, 4 << 20, 16 << 20]
        for s in sizes32:
            print(
                32,
                s,
                Float64(32 * s) / 1e6,
                "cmd_buf",
                _per_launch_us(
                    ctx, f32, 32, base, s, QAIC_DEV_BUF_RESIDENT_CMD_BUF
                ),
            )
        print(
            4,
            64 << 20,
            Float64(4 * (64 << 20)) / 1e6,
            "keep",
            _per_launch_us(
                ctx, f4, 4, base, 64 << 20, QAIC_DEV_BUF_RESIDENT_KEEP
            ),
        )
        print(
            "bloated4",
            1 << 20,
            Float64(4 * (1 << 20)) / 1e6,
            "cmd_buf",
            _per_launch_us(
                ctx, fb, 4, base, 1 << 20, QAIC_DEV_BUF_RESIDENT_CMD_BUF
            ),
        )
        var es = compile_info_npu[_empty4s22]()
        var fs = qaic_load_jit_function(
            ctx,
            es.function_name,
            es.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(es.asm.byte_length()),
        )
        print(
            "4+22 scalars",
            1 << 20,
            Float64(4 * (1 << 20)) / 1e6,
            "cmd_buf",
            _per_launch_scalars_us(ctx, fs, base, 1 << 20),
        )
        print(
            "alternating empty4/bloated4",
            1 << 20,
            Float64(4 * (1 << 20)) / 1e6,
            "cmd_buf",
            _per_launch_alternating_us(ctx, f4, fb, base),
        )
        var e96 = compile_info_npu[_empty96]()
        var f96 = qaic_load_jit_function(
            ctx,
            e96.function_name,
            e96.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(e96.asm.byte_length()),
        )
        print(
            96,
            4096,
            "cmd_buf",
            _per_launch_us(
                ctx, f96, 96, base, 4096, QAIC_DEV_BUF_RESIDENT_CMD_BUF
            ),
        )
        var e128 = compile_info_npu[_empty128]()
        var f128 = qaic_load_jit_function(
            ctx,
            e128.function_name,
            e128.asm.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .as_unsafe_any_origin(),
            UInt64(e128.asm.byte_length()),
        )
        print(
            128,
            4096,
            "cmd_buf",
            _per_launch_us(
                ctx, f128, 128, base, 4096, QAIC_DEV_BUF_RESIDENT_CMD_BUF
            ),
        )
        var dbufs = List[DeviceBuffer[DType.uint8]]()
        var dbases = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        for _ in range(8):
            var d = ctx.enqueue_create_buffer[.uint8](DISTINCT_BYTES)
            dbases.append(
                d.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin()
            )
            dbufs.append(d^)
        ctx.synchronize()
        print(
            "4 distinct buffers",
            DISTINCT_BYTES,
            Float64(4 * DISTINCT_BYTES) / 1e6,
            "same set",
            _per_launch_distinct_us(ctx, f4, dbases, 1),
        )
        print(
            "4 distinct buffers",
            DISTINCT_BYTES,
            Float64(4 * DISTINCT_BYTES) / 1e6,
            "two sets in turn",
            _per_launch_distinct_us(ctx, f4, dbases, 2),
        )
        var e96d = compile_info_npu[_empty96]()
        var f96d = qaic_load_jit_function(
            ctx,
            e96d.function_name,
            e96d.asm.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .as_unsafe_any_origin(),
            UInt64(e96d.asm.byte_length()),
        )
        var sbufs = List[DeviceBuffer[DType.uint8]]()
        var sbases = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        for _ in range(192):
            var d = ctx.enqueue_create_buffer[.uint8](1 << 20)
            sbases.append(
                d.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin()
            )
            sbufs.append(d^)
        ctx.synchronize()
        print(
            "96 distinct 1 MB buffers, same set",
            _per_launch_distinct_us(ctx, f96d, sbases, 1, 96),
        )
        print(
            "96 distinct 1 MB buffers, two sets in turn",
            _per_launch_distinct_us(ctx, f96d, sbases, 2, 96),
        )
        _ = sbufs^
        # The same buffers once the host has written them, as the weights a
        # model loads are.
        var fill = List(
            length=DISTINCT_BYTES,
            fill_with=lambda (i: Int) -> UInt8: UInt8(i & 0xFF),
        )
        for i in range(8):
            ctx.enqueue_copy(dbufs[i], fill)
        ctx.synchronize()
        # This list's last use is an async copy; keep it alive past the sync.
        _ = fill^
        print(
            "4 distinct host-written buffers",
            DISTINCT_BYTES,
            Float64(4 * DISTINCT_BYTES) / 1e6,
            "two sets in turn",
            _per_launch_distinct_us(ctx, f4, dbases, 2),
        )
        # More sets than a core's 3.5 GiB of mappings holds, as the ten
        # three-layer launches of a Gemma4 step each map 1.2 GB of their own.
        for _ in range(16):
            var d = ctx.enqueue_create_buffer[.uint8](DISTINCT_BYTES)
            dbases.append(
                d.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin()
            )
            dbufs.append(d^)
        ctx.synchronize()
        for sets in [2, 3, 4, 6]:
            print(
                "4 distinct buffers",
                DISTINCT_BYTES,
                Float64(4 * DISTINCT_BYTES) / 1e6,
                sets,
                "sets in turn",
                _per_launch_distinct_us(ctx, f4, dbases, sets),
            )
        # One launch at a time, so each pays its whole preparation: a
        # layer-group launch's 128 arguments, six of them 256 MB buffers
        # (the expert weights) and the rest 1 MB, against four arguments.
        var lbufs = List[DeviceBuffer[DType.uint8]]()
        var small = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        for _ in range(4 * 122):
            var d = ctx.enqueue_create_buffer[.uint8](1 << 20)
            small.append(
                d.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin()
            )
            lbufs.append(d^)
        ctx.synchronize()
        var lbases = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        var sbases1 = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        for r in range(4):
            for i in range(6):
                lbases.append(dbases[r * 6 + i])
            for i in range(122):
                lbases.append(small[r * 122 + i])
                sbases1.append(small[r * 122 + i])
        print(
            "sync each: 4 args of 1 MB",
            _per_launch_distinct_us(ctx, f4, small, 1, 4, True),
        )
        print(
            "sync each: 128 args of 1 MB",
            _per_launch_distinct_us(ctx, f128, small, 1, 128, True),
        )
        print(
            "sync each: 128 args of 1 MB, 4 sets in turn",
            _per_launch_distinct_us(ctx, f128, small, 3, 128, True),
        )
        print(
            "sync each: 6 x 256 MB + 122 x 1 MB",
            _per_launch_distinct_us(ctx, f128, lbases, 1, 128, True),
        )
        print(
            "sync each: 6 x 256 MB + 122 x 1 MB, 4 sets in turn",
            _per_launch_distinct_us(ctx, f128, lbases, 4, 128, True),
        )
        print(
            "pipelined: 6 x 256 MB + 122 x 1 MB, 4 sets in turn",
            _per_launch_distinct_us(ctx, f128, lbases, 4, 128),
        )
        var bigs = List[Pointer[NoneType, MutUnsafeAnyOrigin]]()
        for i in range(24):
            bigs.append(dbases[i])
        for n_big in [6, 9]:
            for mb in [64, 128, 192, 256]:
                print(
                    "pipelined:",
                    n_big,
                    "x",
                    mb,
                    "MB + 1 MB rest, 2 / 4 sets in turn",
                    _layerlike_us(ctx, f128, bigs, small, 2, n_big, mb << 20),
                    _layerlike_us(
                        ctx, f128, bigs, small, 24 // n_big, n_big, mb << 20
                    ),
                )
        print(
            "pipelined: 6 x 256 MB deferred + 1 MB rest, 2 / 4 sets in turn",
            _layerlike_us(ctx, f128, bigs, small, 2, 6, 256 << 20, True),
            _layerlike_us(ctx, f128, bigs, small, 4, 6, 256 << 20, True),
        )
        print(
            (
                "pipelined: 6 x 256 MB in per-core sixteenths + 1 MB rest, 2 /"
                " 4 sets in turn"
            ),
            _layerlike_us(
                ctx, f128, bigs, small, 2, 6, 256 << 20, per_core=True
            ),
            _layerlike_us(
                ctx, f128, bigs, small, 4, 6, 256 << 20, per_core=True
            ),
        )
        _ = lbufs^
        _ = dbufs^
        _ = buf^
