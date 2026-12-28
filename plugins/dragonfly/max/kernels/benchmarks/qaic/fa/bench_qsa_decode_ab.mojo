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
#
# Wall time of QSA selected-token decode (`msa_selected_attention_dispatch`)
# at D = 256 with a 2051-token selection per query (64 full key tiles and a
# tail) over 32-token pages, plus short selections, with the decode key split
# forced on (`split`: every core on a slice of each item's selected blocks,
# partials reduced across cores), forced off (`nosplit`: items partitioned
# across cores), or chosen by the kernel's cost rule (`default`). One KV head
# at group 6 and two at group 12 are covered.
#
# Before timing a shape, every arm runs once and must write finite output
# that agrees with `nosplit` within the MSA tolerance, so a timed arm cannot
# be fast by being wrong.
#
# Timing follows `bench_msa_ab`: a `perf_counter_ns` window around `OUTER`
# enqueues, divided by `OUTER`, arms interleaved per rep. Emits `BSAMPLE ...
# ns=` lines; take the median offline.

from std.math import abs, ceildiv, isfinite, max, sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.msa_prefill import (
    MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    msa_selected_attention_dispatch,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime D = 256
comptime PAGE = 32
comptime WIDTH = 2051
comptime CONTEXT = 4099
comptime NUM_LAYERS = 1
comptime ARM_DEFAULT = 0
comptime ARM_SPLIT = 1
comptime ARM_NO_SPLIT = 2
comptime N_ARMS = 3
comptime WARMUP = 2
comptime OUTER = 10
comptime REPS = 8
comptime SENTINEL = Float16(-123)


def _arm_name[arm: Int]() -> StaticString:
    comptime if arm == ARM_DEFAULT:
        return "default"
    elif arm == ARM_SPLIT:
        return "split"
    else:
        return "nosplit"


def bench_shape[
    G: Int, HKV: Int
](ctx: DeviceContext, batch: Int, count: Int = WIDTH) raises:
    comptime HQ = G * HKV
    var pages_per_seq = ceildiv(CONTEXT, PAGE)
    var pages = batch * pages_per_seq
    var q_elems = batch * HQ * D
    var kv_elems = pages * 2 * NUM_LAYERS * PAGE * HKV * D
    var q_host = List(
        length=q_elems,
        fill_with=lambda (i: Int) -> Float16: Float16(
            Float32(i % 2048) / 1024.0 - 1.0
        ),
    )
    var kv_host = List(
        length=kv_elems,
        fill_with=lambda (i: Int) -> Float16: Float16(
            Float32(i % 1999) / 1999.0 - 0.5
        ),
    )
    var sel_host = List(length=batch * WIDTH, fill=Int32(0))
    var cnt_host = List(length=batch, fill=Int32(count))
    var lut_host = List(length=batch * pages_per_seq, fill=UInt32(0))
    var qoff_host = List(
        length=batch + 1, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )
    for b in range(batch):
        for j in range(WIDTH):
            sel_host[b * WIDTH + j] = Int32(j * CONTEXT // WIDTH)
        for p in range(pages_per_seq):
            lut_host[b * pages_per_seq + p] = UInt32(
                pages - 1 - (b * pages_per_seq + p)
            )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var sel_dev = ctx.enqueue_create_buffer[.int32](batch * WIDTH)
    var cnt_dev = ctx.enqueue_create_buffer[.int32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * pages_per_seq)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.enqueue_copy(cnt_dev, cnt_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.synchronize()

    var q_p = q_dev.unsafe_ptr().as_unsafe_any_origin()
    var o_p = o_dev.unsafe_ptr().as_unsafe_any_origin()
    var kv_p = kv_dev.unsafe_ptr().as_unsafe_any_origin()
    var sel_p = sel_dev.unsafe_ptr().as_unsafe_any_origin()
    var cnt_p = cnt_dev.unsafe_ptr().as_unsafe_any_origin()
    var lut_p = lut_dev.unsafe_ptr().as_unsafe_any_origin()
    var qoff_p = qoff_dev.unsafe_ptr().as_unsafe_any_origin()

    def launch[arm: Int]() raises {imm}:
        comptime reach = 0 if arm == ARM_NO_SPLIT else DRAGONFLY_NUM_CORES
        comptime cost = (
            0 if arm == ARM_SPLIT else MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS
        )
        msa_selected_attention_dispatch[HQ, HKV, D, G, WIDTH, reach, cost](
            o_p,
            q_p,
            qoff_p,
            sel_p,
            cnt_p,
            kv_p,
            lut_p,
            batch,
            batch,
            WIDTH,
            PAGE,
            pages_per_seq,
            NUM_LAYERS,
            0,
            Float32(1) / sqrt(Float32(D)),
            ctx,
        )

    def time_arm[arm: Int](rep: Int) raises {imm}:
        var t0 = perf_counter_ns()
        for _ in range(OUTER):
            launch[arm]()
        ctx.synchronize()
        var ns = Int(perf_counter_ns() - t0) // OUTER
        print(
            "BSAMPLE hkv=",
            HKV,
            " batch=",
            batch,
            " items=",
            batch * HKV,
            " selected=",
            count,
            " arm=",
            _arm_name[arm](),
            " rep=",
            rep,
            " ns=",
            ns,
        )

    var reference = List(length=q_elems, fill=Float16(0))
    var got = List(length=q_elems, fill=Float16(0))
    o_dev.enqueue_fill(SENTINEL)
    launch[ARM_NO_SPLIT]()
    ctx.enqueue_copy(reference, o_dev)
    ctx.synchronize()
    var ref_max = Float32(0)
    for i in range(q_elems):
        var want = reference[i]
        if not isfinite(want) or want == SENTINEL:
            raise Error("nosplit left output ", i, " unwritten or nonfinite")
        ref_max = max(ref_max, abs(Float32(want)))
    comptime for a in [ARM_SPLIT, ARM_DEFAULT]:
        o_dev.enqueue_fill(SENTINEL)
        launch[a]()
        ctx.enqueue_copy(got, o_dev)
        ctx.synchronize()
        var err = Float32(0)
        for i in range(q_elems):
            var value = got[i]
            if not isfinite(value) or value == SENTINEL:
                raise Error(
                    _arm_name[a](),
                    " left output ",
                    i,
                    " unwritten or nonfinite",
                )
            err = max(err, abs(Float32(value) - Float32(reference[i])))
        if err > 0.01 or err > 0.1 * ref_max:
            raise Error(
                _arm_name[a](),
                " disagrees with nosplit: max abs ",
                err,
                ", ref max ",
                ref_max,
            )

    for _ in range(WARMUP):
        comptime for a in range(N_ARMS):
            launch[a]()
    ctx.synchronize()
    for rep in range(REPS):
        for slot in range(N_ARMS):
            var arm = (rep + slot) % N_ARMS
            comptime for a in range(N_ARMS):
                if arm == a:
                    time_arm[a](rep)

    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = q_dev^
    _ = o_dev^
    _ = kv_dev^
    _ = sel_dev^
    _ = cnt_dev^
    _ = lut_dev^
    _ = qoff_dev^
    _ = q_host^
    _ = kv_host^
    _ = sel_host^
    _ = cnt_host^
    _ = lut_host^
    _ = qoff_host^


def main() raises:
    with DeviceContext.qaic() as ctx:
        for batch in [1, 2, 4, 8, 10, 11, 12, 15]:
            bench_shape[6, 1](ctx, batch)
        for batch in [1, 2, 4, 7]:
            bench_shape[12, 2](ctx, batch)
        # Short selections, where the tree reduce is not amortized.
        for count in [32, 128, 512]:
            for batch in [1, 4, 11]:
                bench_shape[6, 1](ctx, batch, count)
