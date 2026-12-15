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
"""The GLM-5.3-Flash prefill all-reduce against the mesh, at 8 ranks.

`prefill_allreduce_phase` replaces `allreduce_phase` in the prefill layer
kernels and must give the same bits. Each runs, the way the layer kernels
call it, on its own copy of the same partial sums, and every element of the
two results must match, on every rank. Half the inputs are built so that an
fp32 sum in another rank order rounds differently: the host counts those
elements, which shows that the comparison can fail. Sizes: a decode row, one
piece (128 and 300 tokens) and two pieces (2500 tokens). Then launches of
both kinds and of the library 2-stage collective, which shares the prefill
one's DATA buffer, queue without a drain.

Prints the time of one collective of each kind per size, from launches that
run only that collective.

Needs 8 QAIC devices; devices 0-3 are one card and 4-7 the other.
"""

from std.sys import size_of
from std.testing import assert_equal
from std.time import perf_counter_ns
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import qshmem_allreduce_2stage
from builtin_kernels.qaic.glm53.layer_common import (
    F16Ptr,
    U8Ptr,
    U32Ptr,
    allreduce_begin,
    allreduce_end,
    enqueue_layer,
    prefill_allreduce_phase,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from qshmem_test_utils import qshmem_test_has_devices

comptime N_PES: Int = 8
comptime HIDDEN: Int = 4096
comptime MAX_TOKENS: Int = 2500
comptime MAX_ELEMS: Int = MAX_TOKENS * HIDDEN
comptime TIMING_LAUNCHES: Int = 5

comptime MESH: Int = 1
comptime TWO_STAGE: Int = 2


@inline(.never)
def ar_compare_kernel[
    mode: Int
](
    mesh: F16Ptr,
    two_stage: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """One collective as a layer kernel calls it: the mesh on `mesh` over the
    1-stage DATA buffer, or the prefill one on `two_stage` over the 2-stage
    DATA buffer.

    The mesh takes the put body's entry round: its first launch is the
    process's first qshmem command, so without the round a put can reach a
    peer before that peer has attached its DATA region, which faults the
    device."""
    comptime if mode == MESH:
        allreduce_begin[DRAGONFLY_NUM_CORES, -1, True](
            mesh, nbytes, n_ranks, data, tcm, signals
        )
        allreduce_end[DRAGONFLY_NUM_CORES](n_ranks)
    else:
        prefill_allreduce_phase[DRAGONFLY_NUM_CORES](
            two_stage, nbytes, n_ranks, data, tcm, signals
        )


def _hash(epoch: Int, rank: Int, i: Int) -> UInt32:
    var h = UInt32(((epoch * 131 + rank) * 1000003 + i) * 2654435761 + 12345)
    h = h ^ (h >> 15)
    h = h * 2246822519
    return h ^ (h >> 13)


def _scaled(h: UInt32, low: Int, binades: Int) -> Float32:
    """A random sign and mantissa at a random exponent in
    `[low, low + binades)`."""
    var v = Float32(Int(h & 0x3FF) + 1024) / 1024.0
    var exponent = Int((h >> 10) % UInt32(binades)) + low
    if exponent > 0:
        for _ in range(exponent):
            v *= 2.0
    else:
        for _ in range(-exponent):
            v *= 0.5
    if (h >> 20) & 1 == 1:
        v = -v
    return v


def _input_value(epoch: Int, rank: Int, i: Int) -> Float16:
    """Rank `rank`'s partial sum at element `i`.

    Odd elements are random fp16 values between 2^-14 and 2^6. On even ones
    ranks 0 to 5 hold three large values and their negations and ranks 6 and
    7 two small ones, so the fp32 sum in rank order is exact while a sum that
    adds the small values before the large ones loses their low bits."""
    if i % 2 == 1:
        return _scaled(_hash(epoch, rank, i), -14, 21).cast[DType.float16]()
    if rank >= 6:
        return _scaled(_hash(epoch, rank, i), -12, 4).cast[DType.float16]()
    var big = _scaled(_hash(epoch, rank // 2, i), 6, 5)
    if rank % 2 == 1:
        big = -big
    return big.cast[DType.float16]()


def _host_sum(epoch: Int, i: Int, reverse: Bool) -> Float16:
    var acc = Float32(0)
    for k in range(N_PES):
        var r = N_PES - 1 - k if reverse else k
        acc += _input_value(epoch, r, i).cast[DType.float32]()
    return acc.cast[DType.float16]()


struct _Ranks(Movable):
    var ctxs: DeviceContextArray[N_PES, default_qaic_accelerator()]
    var mesh: Array[DeviceBuffer[DType.float16], N_PES]
    var two_stage: Array[DeviceBuffer[DType.float16], N_PES]
    var library: Array[DeviceBuffer[DType.float16], N_PES]

    def __init__(out self) raises:
        comptime Ctx = DeviceContext[default_qaic_accelerator()]

        def make_ctx(i: Int) raises -> Ctx:
            return DeviceContext.qaic(i)

        var ctx_arr = Array[Ctx, N_PES](fill_with=make_ctx)
        var ctxs = DeviceContextArray[N_PES, default_qaic_accelerator()](
            ctx_arr^
        )

        def make_buf(i: Int) raises {imm ctxs} -> DeviceBuffer[DType.float16]:
            return ctxs[i].enqueue_create_buffer[DType.float16](MAX_ELEMS)

        self.mesh = Array[DeviceBuffer[DType.float16], N_PES](
            fill_with=make_buf
        )
        self.two_stage = Array[DeviceBuffer[DType.float16], N_PES](
            fill_with=make_buf
        )
        self.library = Array[DeviceBuffer[DType.float16], N_PES](
            fill_with=make_buf
        )
        self.ctxs = ctxs^

    def upload(self, epoch: Int, nelems: Int) raises:
        var host = List(length=MAX_ELEMS, fill=Float16(0))
        for r in range(N_PES):
            for i in range(nelems):
                host[i] = _input_value(epoch, r, i)
            self.ctxs[r].enqueue_copy(self.mesh[r], host)
            self.ctxs[r].enqueue_copy(self.two_stage[r], host)
            self.ctxs[r].enqueue_copy(self.library[r], host)
            self.ctxs[r].synchronize()
        # This list's last use is an async copy; keep it alive past the sync.
        _ = host^

    def drain(self) raises:
        for r in range(N_PES):
            self.ctxs[r].synchronize()

    def launch[mode: Int](self, nelems: Int) raises:
        @inline(.always)
        def one[index: Int]() raises {imm self, imm nelems}:
            comptime kernel = ar_compare_kernel[mode]
            var ctx = self.ctxs[index]
            var ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 2]()
            ptrs[0] = Pointer[NoneType, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(self.mesh[index].unsafe_ptr())
            )
            ptrs[1] = Pointer[NoneType, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(self.two_stage[index].unsafe_ptr())
            )
            var ints = StaticTuple[Int, 2](nelems * 2, N_PES)
            enqueue_layer[kernel](
                ctx,
                ptrs,
                ints,
                UInt32(index),
                UInt32(N_PES),
                two_stage_data=mode == TWO_STAGE,
            )

        _launch_per_device[N_PES](one, self.ctxs, "allreduce")

    def launch_library(self, nelems: Int) raises:
        comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
        var ptrs = Array[RawPtr, N_PES](
            fill_with=lambda i: RawPtr(
                unsafe_from_address=Int(self.library[i].unsafe_ptr())
            )
        )
        var counts = Array[Int, N_PES](fill=nelems)
        qshmem_allreduce_2stage[DType.float16](ptrs, ptrs, counts, self.ctxs)

    def read(
        self, rank: Int, buf: DeviceBuffer[DType.float16]
    ) raises -> List[Float16]:
        var host = List(length=MAX_ELEMS, fill=Float16(0))
        self.ctxs[rank].enqueue_copy(host, buf)
        self.ctxs[rank].synchronize()
        return host^


def _check(ranks: _Ranks, epoch: Int, tokens: Int, host_check: Bool) raises:
    """Every element of every rank's two results is the same bits, and the
    mesh's is the same on every rank. With `host_check`, also counts the
    elements that differ from the host's rank-order and reverse-order sums
    (HVX fp32 is not IEEE at the last bit, so those are only reported)."""
    var nelems = tokens * HIDDEN
    var mismatches = 0
    var mesh_off_host = 0
    var two_off_host = 0
    var order_sensitive = 0
    var first = ranks.read(0, ranks.mesh[0])
    for r in range(N_PES):
        var mesh = ranks.read(r, ranks.mesh[r])
        var two = ranks.read(r, ranks.two_stage[r])
        for i in range(nelems):
            var a = mesh[i].to_bits()
            var b = two[i].to_bits()
            if host_check and r == 0:
                var want = _host_sum(epoch, i, False)
                if mesh[i] != want:
                    mesh_off_host += 1
                if two[i] != want:
                    two_off_host += 1
                if want != _host_sum(epoch, i, True):
                    order_sensitive += 1
            if a != b or a != first[i].to_bits():
                if mismatches < 8:
                    print(
                        "  MISMATCH rank",
                        r,
                        "element",
                        i,
                        "mesh",
                        mesh[i],
                        "two-stage",
                        two[i],
                        "host",
                        _host_sum(epoch, i, False) if host_check else Float16(
                            0
                        ),
                    )
                mismatches += 1
    print(
        "  tokens",
        tokens,
        "x",
        N_PES,
        "ranks: mesh vs two-stage mismatches",
        mismatches,
    )
    if host_check:
        print(
            "    rank 0 vs host rank-order fp32 sum: mesh off",
            mesh_off_host,
            "two-stage off",
            two_off_host,
            "| host sums that change with reversed rank order:",
            order_sensitive,
            "of",
            nelems,
        )
    assert_equal(mismatches, 0)


def _time[mode: Int](ranks: _Ranks, tokens: Int) raises -> Float64:
    ranks.launch[mode](tokens * HIDDEN)
    ranks.drain()
    var t0 = perf_counter_ns()
    for _ in range(TIMING_LAUNCHES):
        ranks.launch[mode](tokens * HIDDEN)
    ranks.drain()
    return Float64(perf_counter_ns() - t0) / 1e3 / Float64(TIMING_LAUNCHES)


def main() raises:
    if not qshmem_test_has_devices("test_glm53_prefill_allreduce", N_PES):
        return
    var ranks = _Ranks()
    var epoch = 0
    for tokens in [1, 128, 300, MAX_TOKENS]:
        ranks.upload(epoch, tokens * HIDDEN)
        ranks.launch[MESH](tokens * HIDDEN)
        ranks.launch[TWO_STAGE](tokens * HIDDEN)
        ranks.drain()
        _check(ranks, epoch, tokens, True)
        epoch += 1

    # Queued launches with no drain: each of the compared buffers is reduced
    # twice, around library 2-stage collectives on a third copy.
    print("  queued launches")
    ranks.upload(epoch, 300 * HIDDEN)
    ranks.launch[TWO_STAGE](300 * HIDDEN)
    ranks.launch_library(300 * HIDDEN)
    ranks.launch[MESH](300 * HIDDEN)
    ranks.launch[TWO_STAGE](300 * HIDDEN)
    ranks.launch_library(300 * HIDDEN)
    ranks.launch[MESH](300 * HIDDEN)
    ranks.drain()
    _check(ranks, epoch, 300, False)
    epoch += 1

    print("  us per launch of one collective (", TIMING_LAUNCHES, "launches)")
    for tokens in [128, 1024, MAX_TOKENS]:
        var mesh = _time[MESH](ranks, tokens)
        var two = _time[TWO_STAGE](ranks, tokens)
        print(
            "  tokens",
            tokens,
            "MiB",
            Float64(tokens * HIDDEN * 2) / 1048576.0,
            "mesh",
            mesh,
            "two-stage",
            two,
        )
    print("\nALL CASES PASS")
