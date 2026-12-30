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
"""PDL ordering tests for the SM100 blockwise-FP8 grouped GEMM.

With programmatic dependent launch the GEMM becomes resident while the kernel
before it is still running, so it must read every operand that kernel writes
(A, its scales, the offsets and the expert ids) only after its own
`wait_on_dependent_grids()`.

* `test_late_operands`: a producer releases its dependents on entry, sleeps,
  and only then publishes the operands over zeroed ones. A GEMM that read any
  of them before its wait sees no rows, or zero activations or scales, and
  leaves its output at the sentinel or wrong. The output must match a PDL-off
  run on operands already in place, bit for bit.
* `test_early_release`: a one-thread kernel launched behind the GEMM stamps the
  device clock before and after its own wait. Released after the TMEM
  allocation, it starts while the GEMM is still running, so the two stamps are
  far apart; released at the GEMM's exit, they would nearly coincide.

Every case runs one expert shape, which takes both the 64-row tile and the
swapped decode tile, so each PDL level compiles one set of kernels. The offsets
loads' PTX under PDL is checked in `test_grouped_matmul_pdl`, which compiles
the shared `TileScheduler`.
"""

from std.random import rand
from std.time import global_perf_counter_ns, sleep

from internal_utils import assert_equal
from layout import Idx, TileTensor, row_major
from linalg.grouped_matmul_sm100_blockwise_fp8 import (
    grouped_matmul_dynamic_scaled_fp8,
)
from linalg.grouped_matmul_tile_scheduler import warp_scan_pays
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from std.testing import assert_true

comptime in_type = DType.float8_e4m3fn
comptime out_type = DType.bfloat16
comptime BLOCK = 128
comptime N = 4096
comptime K = 2048
comptime EXPERTS = 2
comptime SENTINEL = Scalar[out_type](7777.0)


def publish_late(
    a_dst: MutPointer[Scalar[in_type], MutUnsafeUntrackedOrigin],
    a_src: MutPointer[Scalar[in_type], MutUnsafeUntrackedOrigin],
    a_len_i: Int32,
    scales_dst: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    scales_src: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    scales_len_i: Int32,
    offsets_dst: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    offsets_src: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    ids_dst: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    ids_src: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    num_groups_i: Int32,
):
    """Releases dependents at once, then publishes the operands late."""
    var num_groups = Int(num_groups_i)
    launch_dependent_grids()
    sleep(0.01)
    var tid = block_idx.x * block_dim.x + thread_idx.x
    var stride = grid_dim.x * block_dim.x
    for i in range(tid, Int(a_len_i), stride):
        a_dst.unsafe_offset(i)[] = a_src.unsafe_offset(i)[]
    for i in range(tid, Int(scales_len_i), stride):
        scales_dst.unsafe_offset(i)[] = scales_src.unsafe_offset(i)[]
    for i in range(tid, num_groups + 1, stride):
        offsets_dst.unsafe_offset(i)[] = offsets_src.unsafe_offset(i)[]
    for i in range(tid, num_groups, stride):
        ids_dst.unsafe_offset(i)[] = ids_src.unsafe_offset(i)[]


def stamp_around_wait(times: MutPointer[UInt64, MutUnsafeUntrackedOrigin]):
    """Records the device clock before and after this grid's own wait."""
    var before = global_perf_counter_ns()
    wait_on_dependent_grids()
    var after = global_perf_counter_ns()
    times[] = before
    times.unsafe_offset(1)[] = after


def _random_buffer[
    dtype: DType
](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[dtype]:
    var host = ctx.enqueue_create_host_buffer[dtype](n)
    rand(host.unsafe_ptr(), n)
    var buf = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(buf, host)
    return buf


struct _Weights(Copyable, Movable):
    """Random expert weights and their scales, shared by every case."""

    var b: DeviceBuffer[in_type]
    var b_scales: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.b = _random_buffer[in_type](ctx, EXPERTS * N * K)
        self.b_scales = _random_buffer[DType.float32](
            ctx, EXPERTS * (N // BLOCK) * (K // BLOCK)
        )


struct _Problem(Copyable, Movable):
    """One call's operands; group `g` has `counts[g]` rows and uses weight
    expert `ids[g]`."""

    var a: DeviceBuffer[in_type]
    var a_scales: DeviceBuffer[DType.float32]
    var offsets: DeviceBuffer[DType.uint32]
    var ids: DeviceBuffer[DType.int32]
    var weights: _Weights
    var num_groups: Int
    var total: Int
    var max_rows: Int

    def __init__(
        out self,
        ctx: DeviceContext,
        weights: _Weights,
        counts: List[Int],
        ids: List[Int],
        random_a: Bool = True,
    ) raises:
        self.weights = weights.copy()
        self.num_groups = len(counts)
        self.total = 0
        self.max_rows = 0
        var off_h = ctx.enqueue_create_host_buffer[DType.uint32](
            self.num_groups + 1
        )
        var ids_h = ctx.enqueue_create_host_buffer[DType.int32](self.num_groups)
        off_h[0] = 0
        for g in range(self.num_groups):
            off_h[g + 1] = off_h[g] + UInt32(counts[g])
            ids_h[g] = Int32(ids[g])
            self.total += counts[g]
            self.max_rows = max(self.max_rows, counts[g])
        # An A-scales row stride that is not 16-byte aligned sends the
        # launcher to the naive kernel, which has no PDL to test.
        assert_true(self.total % 4 == 0, "rows must be a multiple of 4")

        var a_len = self.total * K
        var a_scales_len = (K // BLOCK) * self.total
        if random_a:
            self.a = _random_buffer[in_type](ctx, a_len)
            self.a_scales = _random_buffer[DType.float32](ctx, a_scales_len)
        else:
            self.a = ctx.enqueue_create_buffer[in_type](a_len)
            self.a_scales = ctx.enqueue_create_buffer[DType.float32](
                a_scales_len
            )
            self.a.enqueue_fill(Scalar[in_type](0.5))
            self.a_scales.enqueue_fill(1.0)
        self.offsets = ctx.enqueue_create_buffer[DType.uint32](
            self.num_groups + 1
        )
        self.ids = ctx.enqueue_create_buffer[DType.int32](self.num_groups)
        ctx.enqueue_copy(self.offsets, off_h)
        ctx.enqueue_copy(self.ids, ids_h)
        ctx.synchronize()

    def gemm[
        level: PDLLevel
    ](
        self,
        mut c: DeviceBuffer[out_type],
        estimated_total_m: Int,
        ctx: DeviceContext,
    ) raises:
        """Runs the op on these operands."""
        grouped_matmul_dynamic_scaled_fp8[
            input_scale_granularity="block",
            weight_scale_granularity="block",
            m_scale_granularity=1,
            n_scale_granularity=BLOCK,
            k_scale_granularity=BLOCK,
            transpose_b=True,
            pdl_level=level,
        ](
            TileTensor(c, row_major(self.total, Idx[N])),
            TileTensor(self.a, row_major(self.total, Idx[K])),
            TileTensor(self.weights.b, row_major[EXPERTS, N, K]()),
            TileTensor(self.a_scales, row_major(Idx[K // BLOCK], self.total)),
            TileTensor(
                self.weights.b_scales,
                row_major[EXPERTS, N // BLOCK, K // BLOCK](),
            ),
            TileTensor(self.offsets, row_major(self.num_groups + 1)),
            TileTensor(self.ids, row_major(self.num_groups)),
            max_num_tokens_per_expert=self.max_rows,
            num_active_experts=self.num_groups,
            ctx=ctx,
            estimated_total_m=estimated_total_m,
        )


def _sentinel_buffer(
    ctx: DeviceContext, n: Int
) raises -> DeviceBuffer[out_type]:
    var buf = ctx.enqueue_create_buffer[out_type](n)
    buf.enqueue_fill(SENTINEL)
    return buf


def _assert_same(
    ctx: DeviceContext,
    expect: DeviceBuffer[out_type],
    actual: DeviceBuffer[out_type],
    what: String,
) raises:
    var e = ctx.enqueue_create_host_buffer[out_type](len(expect))
    var a = ctx.enqueue_create_host_buffer[out_type](len(actual))
    ctx.enqueue_copy(e, expect)
    ctx.enqueue_copy(a, actual)
    ctx.synchronize()
    assert_equal(a.as_span(), e.as_span(), what)


def _late_run[
    level: PDLLevel
](
    p: _Problem,
    c_ref: DeviceBuffer[out_type],
    estimated_total_m: Int,
    ctx: DeviceContext,
) raises:
    print("  level", level._level)
    # Run the PDL instantiation once on operands already in place: loading its
    # module on first launch can block the host until the producer below has
    # finished, which would hide the early launch this test needs.
    var c_warm = _sentinel_buffer(ctx, len(c_ref))
    p.gemm[level](c_warm, estimated_total_m, ctx)
    _assert_same(ctx, c_ref, c_warm, "operands in place")

    # The GEMM reads these; the producer overwrites them late.
    var late = p.copy()
    late.a = ctx.enqueue_create_buffer[in_type](len(p.a))
    late.a_scales = ctx.enqueue_create_buffer[DType.float32](len(p.a_scales))
    late.offsets = ctx.enqueue_create_buffer[DType.uint32](len(p.offsets))
    late.ids = ctx.enqueue_create_buffer[DType.int32](len(p.ids))
    late.a.enqueue_fill(0)
    late.a_scales.enqueue_fill(0)
    late.offsets.enqueue_fill(0)
    late.ids.enqueue_fill(0)
    var c = _sentinel_buffer(ctx, len(c_ref))
    ctx.synchronize()

    ctx.enqueue_function[publish_late](
        late.a,
        p.a,
        Int32(len(p.a)),
        late.a_scales,
        p.a_scales,
        Int32(len(p.a_scales)),
        late.offsets,
        p.offsets,
        late.ids,
        p.ids,
        Int32(p.num_groups),
        grid_dim=8,
        block_dim=256,
    )
    late.gemm[level](c, estimated_total_m, ctx)
    _assert_same(ctx, c_ref, c, "late operands")


def test_late_operands(
    weights: _Weights,
    counts: List[Int],
    ids: List[Int],
    estimated_total_m: Int,
    ctx: DeviceContext,
) raises:
    print(
        t"late operands: {len(counts)} groups, estimated rows"
        t" {estimated_total_m}"
    )
    var p = _Problem(ctx, weights, counts, ids)
    var c_ref = _sentinel_buffer(ctx, p.total * N)
    p.gemm[PDLLevel.OFF](c_ref, estimated_total_m, ctx)
    _late_run[PDLLevel.ON](p, c_ref, estimated_total_m, ctx)
    _late_run[PDLLevel.OVERLAP_AT_BEGINNING](p, c_ref, estimated_total_m, ctx)


def test_early_release(weights: _Weights, ctx: DeviceContext) raises:
    print("early release")
    # Only the launch timing is checked, and a host fill of this A with
    # random values would hold the GPU for seconds.
    var p = _Problem(
        ctx,
        weights,
        [3000, 0, 4096, 1, 6000, 3],
        [1, 0, 1, 1, 0, 0],
        random_a=False,
    )
    var c = ctx.enqueue_create_buffer[out_type](p.total * N)
    var times = ctx.enqueue_create_buffer[DType.uint64](2)
    var times_host = ctx.enqueue_create_host_buffer[DType.uint64](2)

    # The first iteration also warms up the kernel instantiation, so a
    # first-launch module load cannot serialize the launches that follow.
    var gaps = List[Int]()
    for i in range(6):
        p.gemm[PDLLevel.OVERLAP_AT_BEGINNING](c, 0, ctx)
        ctx.enqueue_function[stamp_around_wait](
            times,
            grid_dim=1,
            block_dim=1,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        ctx.enqueue_copy(times_host, times)
        ctx.synchronize()
        if i > 0:
            gaps.append(Int(times_host[1] - times_host[0]))
    sort(gaps)
    var gap_ns = gaps[len(gaps) // 2]
    print("  median start-to-release gap (ns):", gap_ns)
    # This GEMM runs for over 100 us; a launch that follows its completion
    # leaves a gap of a few us at most.
    assert_true(
        gap_ns > 20_000,
        String("consumer did not start early: gap ", gap_ns, " ns"),
    )


def main() raises:
    with DeviceContext() as ctx:
        var weights = _Weights(ctx)
        # The 64-row tile: ragged, with an empty group and out-of-order ids.
        test_late_operands(
            weights, [27, 0, 150, 1, 300, 2], [1, 0, 1, 1, 0, 0], 0, ctx
        )
        # The swapped decode tile, a row a group.
        test_late_operands(weights, [1, 1, 1, 1], [0, 1, 1, 0], 4, ctx)
        # Two busy groups of 2 rows among 9 take the decode tile's warp scan.
        comptime assert warp_scan_pays(4, 9)
        test_late_operands(
            weights,
            [0, 0, 0, 2, 0, 0, 0, 2, 0],
            [-1, -1, -1, 1, -1, -1, -1, 0, -1],
            4,
            ctx,
        )
        test_early_release(weights, ctx)
