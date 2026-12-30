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

"""The SM100 attention kernel waits for its PDL predecessor before it reads the
ragged row offsets (NVIDIA B200).

`SM100MHA2Q` is launched with the programmatic stream serialization attribute,
so it can become resident while the kernel launched before it is still running.
With `ragged=True` it reads `input_row_offsets[b]` and `input_row_offsets[b+1]`
to find each sequence. Those reads must come after `wait_on_dependent_grids()`,
because the predecessor may have released its dependents before its stores to
the offsets are visible.

Each iteration launches `_publish_offsets` and then `flash_attention` on the
same stream, with no host synchronisation between them. The producer releases
its dependents on entry, spins until a `globaltimer` deadline, and only then
writes the real offsets over a buffer of zeros. A kernel that reads the offsets
before its wait sees zeros, so every tile whose thread block starts before the
write is invalid and leaves its sentinel value. The output is compared bit for
bit with the output of the same call over the real offsets with no predecessor
in flight.

The reference is the same kernel on the same inputs, so the test checks that the
result does not depend on the predecessor's timing. It does not check attention
accuracy; the oracle tests such as `test_mha_sm100_1q_sink.mojo` do that.

PDL only permits the dependent to start early; the driver is not required to.
Two checks keep a pass meaningful:

- Before the cells at each delay, a probe kernel reads the offsets with a
  volatile load before its own wait, behind the same producer. The test keeps
  launching until the probe has seen the stale zeros `EARLY_REQUIRED` times,
  and reports an environment that does not overlap that often as inconclusive.
- Each iteration times the host from the producer enqueue to the end of the
  `flash_attention` call. The iteration only counts as having an open window if
  the producer's delay is at least `WINDOW_FACTOR` times that host time. A cell
  where fewer than half the iterations have an open window is inconclusive.

The test does not assert which kernel variant each cell dispatches to;
`test_pdl_wait_sass.mojo` checks the wait position of the 2Q and 1Q variants
in SASS.

The test detects a missing wait only while nothing is enqueued on the stream
between the producer and the attention kernel, because the PDL edge is only to
the previous kernel launch.

The stale value is zero, not garbage: a tile that reads a zero length is
invalid and stores nothing, so a kernel that reads early shows up as a
mismatch. Garbage offsets can instead fault with
CUDA_ERROR_ILLEGAL_INSTRUCTION, which poisons the CUDA context for every later
case.
"""

from std.collections import Set
from std.math import align_up, ceildiv, rsqrt
from std.random import random_ui64, seed
from std.sys import get_defined_int
from std.sys.intrinsics import llvm_intrinsic
from std.time import global_perf_counter_ns, perf_counter_ns
from std.utils.numerics import inf

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, TileTensor, row_major
from layout._fillers import random
from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from nn.attention.gpu.mha import flash_attention
from nn.attention.gpu.nvidia.sm100.attention import MHA_PDL_LEVEL
from nn.attention.mha_mask import CausalMask

comptime DT = DType.bfloat16
comptime PAGE = 128
comptime NUM_Q_HEADS = 64
comptime KV_PARAMS = KVCacheStaticParams(num_heads=8, head_size=64)
comptime HEAD = KV_PARAMS.head_size
# The output is a convex combination of V values in [0, 1], so the kernel cannot
# write infinity; an infinite element was never written.
comptime SENTINEL = inf[DT]()

# Threads of the producer block. Each thread publishes one offset.
comptime PRODUCER_THREADS = 32
# Launches of the probe kernel that must start before the producer's write.
comptime EARLY_REQUIRED = 5
comptime PROBE_MAX_LAUNCHES = 60
# The producer's delay must be at least this many times the host time from the
# producer enqueue to the end of the attention call.
comptime WINDOW_FACTOR = 4

# `PagedKVCache` reads its lookup table in SIMD chunks, so a row's stride is a
# multiple of 8 and at least `cols + 15`.
comptime LUT_TAIL_PAD = 16

comptime Collection = PagedKVCacheCollection[
    DT,
    KV_PARAMS,
    PAGE,
    MutUnsafeUntrackedOrigin,
    ImmUnsafeUntrackedOrigin,
    ImmUnsafeUntrackedOrigin,
    MutUnsafeUntrackedOrigin,
]


def padded_lut_cols(cols: Int) -> Int:
    return align_up(cols, 8) + LUT_TAIL_PAD


# `nanosleep` can sleep for less than requested (PTX allows 0 to 2x), so the
# delay is a `globaltimer` deadline and `nanosleep` only paces the poll.
def _publish_offsets(
    dst: MutPointer[Scalar[DType.uint32], MutUnsafeUntrackedOrigin],
    src: ImmPointer[Scalar[DType.uint32], ImmUnsafeUntrackedOrigin],
    n: Int32,
    delay_us: Int32,
):
    """Releases the dependent grid on entry, spins, then publishes `src`."""
    launch_dependent_grids()
    var deadline = global_perf_counter_ns() + UInt64(delay_us) * 1000
    while global_perf_counter_ns() < deadline:
        llvm_intrinsic["llvm.nvvm.nanosleep", NoneType](Int32(50_000))
    var i = thread_idx.x
    if i < Int(n):
        dst.unsafe_offset(i)[] = src.unsafe_offset(i)[]


def _probe(
    seen_before_wait: MutPointer[
        Scalar[DType.uint32], MutUnsafeUntrackedOrigin
    ],
    seen_after_wait: MutPointer[Scalar[DType.uint32], MutUnsafeUntrackedOrigin],
    offsets: MutPointer[Scalar[DType.uint32], MutUnsafeUntrackedOrigin],
    n: Int32,
):
    """Records the offsets it sees before and after its PDL wait."""
    var i = thread_idx.x
    if i < Int(n):
        seen_before_wait.unsafe_offset(i)[] = offsets.unsafe_offset(
            i
        ).unsafe_load[volatile=True]()
    wait_on_dependent_grids()
    if i < Int(n):
        seen_after_wait.unsafe_offset(i)[] = offsets.unsafe_offset(
            i
        ).unsafe_load[volatile=True]()


def _stale_window_opens(ctx: DeviceContext, delay_us: Int) raises:
    """Raises unless a PDL dependent of the producer starts before its write.

    The probe reads `offsets` with a volatile load above its wait. A dependent
    that starts early reads the stale zeros; after its wait it must read the
    real offsets. The first launch loads the probe's module while the producer
    runs, so it starts late and is not counted.
    """
    var n = 9
    var real_h = ctx.enqueue_create_host_buffer[.uint32](n)
    var zeros_h = ctx.enqueue_create_host_buffer[.uint32](n)
    var before_h = ctx.enqueue_create_host_buffer[.uint32](n)
    var after_h = ctx.enqueue_create_host_buffer[.uint32](n)
    ctx.synchronize()
    for i in range(n):
        # Index 0 is 0 in the real offsets too, so it cannot tell stale from
        # real; every other entry is nonzero.
        real_h[i] = UInt32(i * 5)
        zeros_h[i] = 0
    var real = ctx.enqueue_create_buffer[.uint32](n)
    var live = ctx.enqueue_create_buffer[.uint32](n)
    var before = ctx.enqueue_create_buffer[.uint32](n)
    var after = ctx.enqueue_create_buffer[.uint32](n)
    ctx.enqueue_copy(real, real_h)
    ctx.synchronize()

    var early = 0
    var launches = 0
    while early < EARLY_REQUIRED and launches <= PROBE_MAX_LAUNCHES:
        var attempt = launches
        launches += 1
        ctx.enqueue_copy(live, zeros_h)
        ctx.enqueue_function[_publish_offsets](
            live,
            real,
            Int32(n),
            Int32(delay_us),
            grid_dim=1,
            block_dim=PRODUCER_THREADS,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        ctx.enqueue_function[_probe](
            before,
            after,
            live,
            Int32(n),
            grid_dim=1,
            block_dim=PRODUCER_THREADS,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        ctx.enqueue_copy(before_h, before)
        ctx.enqueue_copy(after_h, after)
        ctx.synchronize()
        if attempt == 0:
            continue
        for i in range(n):
            if after_h[i] != real_h[i]:
                raise Error(
                    "the probe read "
                    + String(after_h[i])
                    + " at index "
                    + String(i)
                    + " after its PDL wait, expected "
                    + String(real_h[i])
                )
        var stale = True
        for i in range(1, n):
            stale = stale and before_h[i] == 0
        if stale:
            early += 1
    print(
        "early probe launches:",
        early,
        "/",
        EARLY_REQUIRED,
        "required,",
        launches - 1,
        "checked, delay_us =",
        delay_us,
    )
    if early < EARLY_REQUIRED:
        raise Error(
            "INCONCLUSIVE: only "
            + String(early)
            + " of "
            + String(launches - 1)
            + " probe launches started before the producer published, "
            + String(EARLY_REQUIRED)
            + " needed at delay_us = "
            + String(delay_us)
            + ", so this environment cannot reliably exercise the PDL wait"
        )


struct _Inputs(Movable):
    """The real inputs of one cell.

    The real row offsets live in `offs_real`; `offs_live` is the copy the
    producer overwrites.
    """

    var batch: Int
    var total_q: Int
    var max_prompt: Int
    var max_ctx: Int
    var num_blocks: Int
    var lut_cols: Int
    var scale: Float32
    var q: DeviceBuffer[DT]
    var blocks: DeviceBuffer[DT]
    var lut: DeviceBuffer[.uint32]
    var cache_lengths: DeviceBuffer[.uint32]
    var offs_real: DeviceBuffer[.uint32]
    var offs_live: DeviceBuffer[.uint32]
    var zeros_host: HostBuffer[.uint32]

    def __init__(
        out self, ctx: DeviceContext, valid: List[Int], cache: List[Int]
    ) raises:
        var batch = len(valid)
        var total_q = 0
        var max_prompt = 0
        var max_ctx = 0
        for b in range(batch):
            total_q += valid[b]
            max_prompt = max(max_prompt, valid[b])
            max_ctx = max(max_ctx, cache[b] + valid[b])
        var pages_per_seq = ceildiv(max_ctx, PAGE)
        var num_blocks = pages_per_seq * batch + 4
        var lut_cols = padded_lut_cols(pages_per_seq)

        var offs_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
        var cache_h = ctx.enqueue_create_host_buffer[.uint32](batch)
        var zeros_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
        var lut_h = ctx.enqueue_create_host_buffer[.uint32](batch * lut_cols)
        ctx.synchronize()
        var running = UInt32(0)
        for b in range(batch):
            offs_h[b] = running
            running += UInt32(valid[b])
            cache_h[b] = UInt32(cache[b])
            zeros_h[b] = 0
        offs_h[batch] = running
        zeros_h[batch] = 0

        # Unique physical pages per (sequence, page). Columns past a
        # sequence's pages are never read.
        for i in range(batch * lut_cols):
            lut_h[i] = 0
        var used = Set[Int]()
        for b in range(batch):
            for p in range(ceildiv(cache[b] + valid[b], PAGE)):
                var page = Int(random_ui64(0, UInt64(num_blocks - 1)))
                while page in used:
                    page = Int(random_ui64(0, UInt64(num_blocks - 1)))
                used.add(page)
                lut_h[b * lut_cols + p] = UInt32(page)

        var q_size = total_q * NUM_Q_HEADS * HEAD
        var q_h = ctx.enqueue_create_host_buffer[DT](q_size)
        random(TileTensor(q_h, row_major(total_q, Idx[NUM_Q_HEADS], Idx[HEAD])))
        var blocks_size = num_blocks * 2 * PAGE * KV_PARAMS.num_heads * HEAD
        var blocks_h = ctx.enqueue_create_host_buffer[DT](blocks_size)
        random(TileTensor(blocks_h, row_major(Int64(blocks_size))))

        self.batch = batch
        self.total_q = total_q
        self.max_prompt = max_prompt
        self.max_ctx = max_ctx
        self.num_blocks = num_blocks
        self.lut_cols = lut_cols
        self.scale = rsqrt(Float32(HEAD))
        self.zeros_host = zeros_h^
        self.q = ctx.enqueue_create_buffer[DT](q_size)
        self.blocks = ctx.enqueue_create_buffer[DT](blocks_size)
        self.lut = ctx.enqueue_create_buffer[.uint32](batch * lut_cols)
        self.cache_lengths = ctx.enqueue_create_buffer[.uint32](batch)
        self.offs_real = ctx.enqueue_create_buffer[.uint32](batch + 1)
        self.offs_live = ctx.enqueue_create_buffer[.uint32](batch + 1)
        ctx.enqueue_copy(self.q, q_h)
        ctx.enqueue_copy(self.blocks, blocks_h)
        ctx.enqueue_copy(self.lut, lut_h)
        ctx.enqueue_copy(self.cache_lengths, cache_h)
        ctx.enqueue_copy(self.offs_real, offs_h)
        ctx.synchronize()

    def attend(
        mut self,
        ctx: DeviceContext,
        mut out_dev: DeviceBuffer[DT],
        live_offsets: Bool,
        num_partitions: Optional[Int],
    ) raises:
        """Runs the public ragged paged entry, as the sink and WS tests do.

        Reads `offs_live` if `live_offsets`, else `offs_real`.
        """
        # `copy()` is a second handle to the same device memory, not a
        # snapshot: the kernel must see what the producer writes later.
        var offsets = (
            self.offs_live.copy() if live_offsets else self.offs_real.copy()
        )
        comptime BlocksLayout = Collection.blocks_tt_layout
        var shape = Coord[*BlocksLayout.shape_types]()
        shape[0] = Int64(self.num_blocks)
        shape[2] = Int64(1)
        var strides = Coord[*BlocksLayout.stride_types]()
        strides[0] = Int64(2 * PAGE * KV_PARAMS.num_heads * HEAD)
        strides[1] = Int64(PAGE * KV_PARAMS.num_heads * HEAD)
        var blocks_tt = TileTensor(self.blocks, BlocksLayout(shape, strides))
        var offsets_tt = TileTensor(
            offsets, row_major(Int64(len(offsets)))
        ).as_imm()
        var cache_tt = (
            TileTensor(self.cache_lengths, row_major(Int64(self.batch)))
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var lut_tt = (
            TileTensor(
                self.lut, row_major(Int64(self.batch), Int64(self.lut_cols))
            )
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var kv = Collection(
            blocks_tt.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            cache_tt,
            lut_tt,
            UInt32(self.max_prompt),
            UInt32(self.max_ctx),
        )
        var q_tt = TileTensor(
            self.q, row_major(self.total_q, Idx[NUM_Q_HEADS], Idx[HEAD])
        ).as_imm()
        var out_tt = TileTensor(
            out_dev, row_major(self.total_q, Idx[NUM_Q_HEADS], Idx[HEAD])
        )
        flash_attention[ragged=True](
            out_tt,
            q_tt,
            kv.get_key_cache(0),
            kv.get_value_cache(0),
            CausalMask(),
            offsets_tt,
            self.scale,
            ctx,
            num_partitions=num_partitions,
        )


def _run_cell(
    ctx: DeviceContext,
    label: String,
    valid: List[Int],
    cache: List[Int],
    num_partitions: Optional[Int],
    delay_us: Int,
    iters: Int,
) raises -> Bool:
    """Returns False if any iteration differs from the reference.

    Raises if the reference is unusable or the window was open in fewer than
    half the iterations.
    """
    print("cell", label, "delay_us =", delay_us)
    if len(valid) + 1 > PRODUCER_THREADS:
        raise Error(
            label
            + ": the producer publishes at most "
            + String(PRODUCER_THREADS)
            + " offsets"
        )
    var inp = _Inputs(ctx, valid, cache)
    var out_size = inp.total_q * NUM_Q_HEADS * HEAD
    var out_ref = ctx.enqueue_create_buffer[DT](out_size)
    var out_live = ctx.enqueue_create_buffer[DT](out_size)
    var ref_h = ctx.enqueue_create_host_buffer[DT](out_size)
    var got_h = ctx.enqueue_create_host_buffer[DT](out_size)
    var sentinel_h = ctx.enqueue_create_host_buffer[DT](out_size)
    ctx.synchronize()
    for i in range(out_size):
        sentinel_h[i] = SENTINEL

    # The reference runs over the real offsets with no producer. It also loads
    # the kernel module, so the timed iterations below are not delayed by it.
    ctx.enqueue_copy(out_ref, sentinel_h)
    inp.attend(ctx, out_ref, False, num_partitions)
    ctx.enqueue_copy(ref_h, out_ref)
    ctx.synchronize()
    var sentinel_bits = SENTINEL.to_bits()
    for i in range(out_size):
        var v = ref_h[i].cast[DType.float32]()
        if v != v:
            raise Error(label + ": the reference holds a NaN at " + String(i))
        if ref_h[i].to_bits() == sentinel_bits:
            raise Error(
                label
                + ": the reference holds the sentinel value at "
                + String(i)
            )

    var open_windows = 0
    var bad_iters = 0
    var worst_host_us = 0
    for it in range(iters):
        ctx.enqueue_copy(inp.offs_live, inp.zeros_host)
        ctx.enqueue_copy(out_live, sentinel_h)
        # Nothing may be enqueued between these two launches (see the module
        # docstring).
        var t0 = perf_counter_ns()
        ctx.enqueue_function[_publish_offsets](
            inp.offs_live,
            inp.offs_real,
            Int32(inp.batch + 1),
            Int32(delay_us),
            grid_dim=1,
            block_dim=PRODUCER_THREADS,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        inp.attend(ctx, out_live, True, num_partitions)
        var host_ns = perf_counter_ns() - t0
        ctx.enqueue_copy(got_h, out_live)
        ctx.synchronize()
        worst_host_us = max(worst_host_us, host_ns // 1000)
        if host_ns * WINDOW_FACTOR <= delay_us * 1000:
            open_windows += 1

        var bad = 0
        var unwritten = 0
        var first = -1
        for i in range(out_size):
            var g = got_h[i].to_bits()
            if g != ref_h[i].to_bits():
                bad += 1
                if first < 0:
                    first = i
            if g == sentinel_bits:
                unwritten += 1
        if bad != 0:
            bad_iters += 1
            print(
                "  FAIL:",
                label,
                "delay_us =",
                delay_us,
                "iter",
                it,
                "-",
                bad,
                "/",
                out_size,
                "elements differ from the run over the real offsets, first at",
                first,
                "; still the sentinel:",
                unwritten,
            )

    print(
        "  window open in",
        open_windows,
        "/",
        iters,
        "iterations, worst host time",
        worst_host_us,
        "us",
    )
    if bad_iters != 0:
        print(
            "FAIL:", label, "delay_us =", delay_us, "-", bad_iters, "/", iters
        )
        return False
    if open_windows * 2 < iters:
        raise Error(
            "INCONCLUSIVE: "
            + label
            + " had the producer's "
            + String(delay_us)
            + " us delay at least "
            + String(WINDOW_FACTOR)
            + "x the host time in only "
            + String(open_windows)
            + " of "
            + String(iters)
            + " iterations"
        )
    print("PASS:", label, "delay_us =", delay_us, "x", iters)
    return True


def main() raises:
    comptime if MHA_PDL_LEVEL == PDLLevel.OFF:
        print("SKIPPED: MHA_PDL is off, the attention kernel has no PDL launch")
        return

    var iters = get_defined_int["PDL_ROW_OFFSETS_ITERS", 6]()
    seed(0x3980)
    var ok = True
    with DeviceContext() as ctx:
        # The result must not depend on how long the producer keeps the
        # offsets unpublished: a kernel that waits is right at any delay.
        for delay_us in [2000, 6000]:
            _stale_window_opens(ctx, delay_us)
            # Prefill, 320 new tokens per sequence, no cache. With the GQA
            # heads fused into the tile it has 10 prompt tiles per KV head,
            # more CTAs than a B200 has SMs.
            ok = (
                _run_cell(
                    ctx,
                    "prefill_320",
                    List[Int](length=8, fill=320),
                    List[Int](length=8, fill=0),
                    Optional[Int](),
                    delay_us,
                    iters,
                )
                and ok
            )
            # Decode, one new token per sequence over a 1024-token cache,
            # split into two partitions.
            ok = (
                _run_cell(
                    ctx,
                    "decode_split2",
                    List[Int](length=8, fill=1),
                    List[Int](length=8, fill=1024),
                    Optional[Int](2),
                    delay_us,
                    iters,
                )
                and ok
            )
    if not ok:
        raise Error("the attention kernel read the row offsets before its wait")
    print("test_mha_sm100_pdl_row_offsets: ALL PASSED")
