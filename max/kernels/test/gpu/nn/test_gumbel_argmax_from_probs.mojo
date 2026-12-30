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
"""Correctness tests for `nn.topk.gumbel_sampling_fused_gpu[from_probs=True]`.

The kernel draws one token per row proportionally to a row of unnormalized
probabilities, by Gumbel-max over `ln(p)` with in-kernel noise seeded per
row. Speculative decoding samples its rejection residual with it.

The noise is a fixed function of `(seed, vocab_position)`, so the tests are
deterministic: the frequency check draws once per distinct seed and compares
pooled frequencies against the distribution, and the structural checks pin
the contracts the sampler relies on -- zero mass never wins, row scaling
does not matter, and equal seeds draw with equal noise.
"""

from max.gpu import thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
)
from layout import TileTensor, row_major
from std.math import sqrt
from std.time import sleep
from std.testing import assert_equal, assert_true

from nn.topk import _gumbel_argmax_fused_kernel, gumbel_sampling_fused_gpu


def _draw(
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    probs: List[Float64],
    seeds: List[UInt64],
) raises -> List[Int]:
    """Runs one launch and returns the drawn token per row."""
    var probs_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    var seeds_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    for row in range(rows):
        for col in range(d):
            probs_host[row * d + col] = Float32(probs[row * d + col])
        seeds_host[row] = seeds[row]

    var probs_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var out_dev = ctx.enqueue_create_buffer[.int64](rows)
    ctx.enqueue_copy(probs_dev, probs_host)
    ctx.enqueue_copy(seeds_dev, seeds_host)

    gumbel_sampling_fused_gpu[from_probs=True](
        ctx,
        TileTensor(probs_dev, row_major(rows, d)),
        TileTensor(out_dev, row_major(rows)),
        seed=TileTensor(seeds_dev, row_major(rows))
        .as_unsafe_any_origin()
        .as_imm(),
    )

    var out_host = ctx.enqueue_create_host_buffer[.int64](rows)
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var out = List[Int]()
    for row in range(rows):
        out.append(Int(out_host[row]))

    _ = probs_dev^
    _ = seeds_dev^
    _ = out_dev^
    return out^


def test_frequencies_match_distribution(ctx: DeviceContext) raises:
    """Pooled draw frequencies over distinct seeds match the distribution.

    Every row carries the same 8-way distribution (deliberately unnormalized)
    and its own seed, so the rows are independent draws. The tolerance is
    five binomial standard deviations plus slack; with fixed seeds the test
    is deterministic, the statistics only size the bound.
    """
    comptime d = 8
    var rows = 16384
    var weights: List[Float64] = [
        0.30,
        0.20,
        0.15,
        0.12,
        0.10,
        0.08,
        0.04,
        0.01,
    ]

    var probs = List[Float64]()
    var seeds = List[UInt64]()
    for row in range(rows):
        for col in range(d):
            # Unnormalized on purpose: scaled by 3.
            probs.append(weights[col] * 3.0)
        seeds.append(UInt64(row))

    var out = _draw(ctx, rows, d, probs, seeds)

    var counts = List[Int]()
    for _ in range(d):
        counts.append(0)
    for row in range(rows):
        counts[out[row]] += 1

    for col in range(d):
        var p = weights[col]
        var freq = Float64(counts[col]) / Float64(rows)
        var tol = 5.0 * sqrt(p * (1.0 - p) / Float64(rows)) + 1e-3
        assert_true(
            abs(freq - p) < tol,
            String(t"token {col}: frequency {freq} != {p} (tol {tol})"),
        )


def test_zero_mass_never_wins(ctx: DeviceContext, d: Int) raises:
    """Tokens with zero probability are never drawn.

    Rows carry mass on exactly one token (a different one per row), so the
    draw is forced. This is the property that lets the rejection sampler use
    `max(p - q, 0)` rows directly: zeroed-out tokens cannot resurface. The
    odd `d` also exercises the kernel's ragged tail path.
    """
    var rows = 64

    var probs = List[Float64]()
    var seeds = List[UInt64]()
    for row in range(rows):
        for col in range(d):
            probs.append(0.5 if col == (row * 7919) % d else 0.0)
        seeds.append(UInt64(row * 31 + 7))

    var out = _draw(ctx, rows, d, probs, seeds)
    for row in range(rows):
        assert_equal(
            out[row],
            (row * 7919) % d,
            String(t"row {row}: drew a zero-mass token {out[row]}"),
        )


def test_equal_seeds_share_noise(ctx: DeviceContext) raises:
    """Rows with equal probabilities and equal seeds draw the same token.

    Speculative decoding passes one seed per request, repeated across its
    draft positions, so that a request's positions race against one shared
    noise row. Scaling a row must not change its draw either, since the
    input is unnormalized.
    """
    comptime d = 512
    var rows = 6
    var seeds: List[UInt64] = [42, 42, 43, 42, 1, 2]

    var probs = List[Float64]()
    for row in range(rows):
        for col in range(d):
            var h = (col * 2654435761) % 1_000_003
            var p = Float64(h) / 1_000_003.0 + 0.001
            # Rows 0-2 and 4-5 share one distribution; row 3 is it scaled.
            probs.append(p * 1000.0 if row == 3 else p)

    var out = _draw(ctx, rows, d, probs, seeds)
    assert_equal(out[0], out[1], "equal seed + equal probs must agree")
    assert_equal(out[0], out[3], "scaling a row must not change the draw")
    # Different seeds are only overwhelmingly likely to differ; assert the
    # specific fixed seeds here do, so a stuck RNG cannot pass silently.
    var pair_a_differs = out[0] != out[2]
    var pair_b_differs = out[4] != out[5]
    assert_true(
        pair_a_differs or pair_b_differs,
        "distinct seeds produced identical draws for every pair",
    )


def _publish_seeds_late(
    seeds: MutPointer[UInt64, MutUnsafeUntrackedOrigin],
    rows: Int32,
    delay_us: Int32,
):
    """Releases the dependent grid, sleeps, then writes `seeds[row] = row`."""
    launch_dependent_grids()
    sleep(Float64(delay_us) * 1e-6)
    var row = Int(thread_idx.x)
    if row < Int(rows):
        seeds.unsafe_offset(row).unsafe_store(UInt64(row))


def test_seeds_from_pdl_predecessor(ctx: DeviceContext) raises:
    """Seeds that the kernel launched just before writes reach the draw.

    The rejection sampler's seeds come from the kernel launched right before
    it, and the sampler launches with PDL, so it can start before that kernel
    ends. The producer here releases its dependent at once and writes the seeds
    only after a delay. A sampler that reads its seeds before the PDL wait draws
    with the stale all-ones seeds. Uniform rows make each draw depend only on
    its seed, so a stale seed moves the token. The driver may not overlap every
    launch, so the check runs over several.
    """
    comptime d = 1024
    comptime rows = 64
    comptime launches = 8
    var probs = List[Float64]()
    var seeds = List[UInt64]()
    for row in range(rows):
        for _ in range(d):
            probs.append(1.0)
        seeds.append(UInt64(row))
    var want = _draw(ctx, rows, d, probs, seeds)

    var probs_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    for i in range(rows * d):
        probs_host[i] = 1.0
    var probs_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var out_dev = ctx.enqueue_create_buffer[.int64](rows)
    var out_host = ctx.enqueue_create_host_buffer[.int64](rows)
    ctx.enqueue_copy(probs_dev, probs_host)

    for launch in range(launches):
        ctx.enqueue_memset[.uint64](seeds_dev, UInt64.max)
        ctx.enqueue_function[_publish_seeds_late](
            seeds_dev,
            Int32(rows),
            Int32(2000),
            grid_dim=1,
            block_dim=rows,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        gumbel_sampling_fused_gpu[from_probs=True](
            ctx,
            TileTensor(probs_dev, row_major(rows, d)),
            TileTensor(out_dev, row_major(rows)),
            seed=TileTensor(seeds_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
        )
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()
        for row in range(rows):
            assert_equal(
                Int(out_host[row]),
                want[row],
                String(t"launch {launch}, row {row}: drew with a stale seed"),
            )

    _ = probs_dev^
    _ = seeds_dev^
    _ = out_dev^


def test_empty_batch(ctx: DeviceContext) raises:
    """Zero rows must be a no-op, not a zero-sized grid launch.

    The rejection sampler runs with no rows on every step that has no drafts
    to verify, so the empty batch is a normal input.
    """
    comptime d = 1024
    var probs_dev = ctx.enqueue_create_buffer[.float32](0)
    var out_dev = ctx.enqueue_create_buffer[.int64](0)
    gumbel_sampling_fused_gpu[from_probs=True](
        ctx,
        TileTensor(probs_dev, row_major(0, d)),
        TileTensor(out_dev, row_major(0)),
    )
    ctx.synchronize()
    _ = probs_dev^
    _ = out_dev^


def test_split_matches_single(ctx: DeviceContext, rows: Int, d: Int) raises:
    comptime hw_info = ctx.default_device_info
    comptime block_size = hw_info.max_thread_block_size
    var blocks_per_row = Int32(hw_info.sm_count // rows)
    assert_true(blocks_per_row > 1, "test shape must select multiple blocks")

    var probs_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    var seeds_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    for row in range(rows):
        seeds_host[row] = UInt64(0xC001D00D + row * 104729)
        for col in range(d):
            var key = (row * 8191 + col * 65537) % 1009
            var probability = Float32(key + 1) / 1009.0
            if key % 17 == 0:
                probability = 0.0
            elif key % 13 < 2:
                probability = 0.25
            probs_host[row * d + col] = probability

    var probs_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var single_out_dev = ctx.enqueue_create_buffer[.int64](rows)
    var split_out_dev = ctx.enqueue_create_buffer[.int64](rows)
    var partials_dev = ctx.enqueue_create_buffer[.uint8](
        rows * Int(blocks_per_row) * 16
    )
    var counters_dev = ctx.enqueue_create_buffer[.int32](rows)
    ctx.enqueue_copy(probs_dev, probs_host)
    ctx.enqueue_copy(seeds_dev, seeds_host)
    ctx.enqueue_memset(counters_dev, Int32(0))

    var probs = (
        TileTensor(probs_dev, row_major(rows, d))
        .as_unsafe_any_origin()
        .as_imm()
    )
    var seeds = (
        TileTensor(seeds_dev, row_major(rows)).as_unsafe_any_origin().as_imm()
    )
    var single_out = TileTensor(single_out_dev, row_major(rows))
    var split_out = TileTensor(split_out_dev, row_major(rows))
    var no_temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    var no_partials: Optional[MutPointer[UInt8, MutAnyOrigin]] = None
    var no_counters: Optional[MutPointer[Int32, MutAnyOrigin]] = None
    var no_sub: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    var no_fallback: Optional[ImmPointer[Int64, ImmAnyOrigin]] = None
    var no_sub_rows: Optional[ImmPointer[Int64, ImmUnsafeUntrackedOrigin]] = {}
    var partials = Optional[MutPointer[UInt8, MutAnyOrigin]](
        partials_dev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    )
    var counters = Optional[MutPointer[Int32, MutAnyOrigin]](
        counters_dev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    )

    comptime single_kernel = _gumbel_argmax_fused_kernel[
        DType.float32,
        DType.int64,
        probs.LayoutType,
        single_out.LayoutType,
        from_probs=True,
        multi_block=False,
        InputEngine=probs.Engine,
        OutIdxEngine=single_out.Engine,
    ]
    comptime split_kernel = _gumbel_argmax_fused_kernel[
        DType.float32,
        DType.int64,
        probs.LayoutType,
        split_out.LayoutType,
        from_probs=True,
        multi_block=True,
        InputEngine=probs.Engine,
        OutIdxEngine=split_out.Engine,
    ]
    ctx.enqueue_function[single_kernel](
        probs,
        single_out,
        no_temperature,
        Optional(seeds.unsafe_ptr()),
        Int32(1),
        no_partials,
        no_counters,
        no_sub,
        no_fallback,
        no_sub_rows,
        grid_dim=rows,
        block_dim=block_size,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
    ctx.enqueue_function[split_kernel](
        probs,
        split_out,
        no_temperature,
        Optional(seeds.unsafe_ptr()),
        blocks_per_row,
        partials,
        counters,
        no_sub,
        no_fallback,
        no_sub_rows,
        grid_dim=rows * Int(blocks_per_row),
        block_dim=block_size,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )

    with single_out_dev.map_to_host() as single_host, split_out_dev.map_to_host() as split_host:
        for row in range(rows):
            assert_equal(
                split_host[row],
                single_host[row],
                String(t"rows={rows}, d={d}, row={row}"),
            )

    _ = probs_dev^
    _ = seeds_dev^
    _ = single_out_dev^
    _ = split_out_dev^
    _ = partials_dev^
    _ = counters_dev^


def test_dispatch_split_matches_single(ctx: DeviceContext) raises:
    """`gumbel_sampling_fused_gpu` takes the split for one wide row.

    Batch 1 with the MiniMax vocabulary passes the host-side split gate, so
    the function allocates the scratch buffers and launches the multi-block
    kernel itself. The draw must equal the single-block kernel's.
    """
    comptime block_size = ctx.default_device_info.max_thread_block_size
    comptime rows = 1
    comptime d = 200064

    var probs_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    var seeds_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    seeds_host[0] = 0xC001D00D
    for col in range(d):
        probs_host[col] = Float32((col * 65537) % 1009 + 1) / 1009.0

    var probs_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var single_out_dev = ctx.enqueue_create_buffer[.int64](rows)
    var fused_out_dev = ctx.enqueue_create_buffer[.int64](rows)
    ctx.enqueue_copy(probs_dev, probs_host)
    ctx.enqueue_copy(seeds_dev, seeds_host)

    var probs = (
        TileTensor(probs_dev, row_major(rows, d))
        .as_unsafe_any_origin()
        .as_imm()
    )
    var seeds = (
        TileTensor(seeds_dev, row_major(rows)).as_unsafe_any_origin().as_imm()
    )
    var single_out = TileTensor(single_out_dev, row_major(rows))
    var no_temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    var no_partials: Optional[MutPointer[UInt8, MutAnyOrigin]] = None
    var no_counters: Optional[MutPointer[Int32, MutAnyOrigin]] = None
    var no_sub: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    var no_fallback: Optional[ImmPointer[Int64, ImmAnyOrigin]] = None
    var no_sub_rows: Optional[ImmPointer[Int64, ImmUnsafeUntrackedOrigin]] = {}

    comptime single_kernel = _gumbel_argmax_fused_kernel[
        DType.float32,
        DType.int64,
        probs.LayoutType,
        single_out.LayoutType,
        from_probs=True,
        multi_block=False,
        InputEngine=probs.Engine,
        OutIdxEngine=single_out.Engine,
    ]
    ctx.enqueue_function[single_kernel](
        probs,
        single_out,
        no_temperature,
        Optional(seeds.unsafe_ptr()),
        Int32(1),
        no_partials,
        no_counters,
        no_sub,
        no_fallback,
        no_sub_rows,
        grid_dim=rows,
        block_dim=block_size,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
    gumbel_sampling_fused_gpu[from_probs=True](
        ctx, probs, TileTensor(fused_out_dev, row_major(rows)), seed=seeds
    )

    with single_out_dev.map_to_host() as single_host, fused_out_dev.map_to_host() as fused_host:
        assert_equal(fused_host[0], single_host[0])

    _ = probs_dev^
    _ = seeds_dev^
    _ = single_out_dev^
    _ = fused_out_dev^


def _draw_residual(
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    probs: List[Float64],
    proposal: List[Float64],
    seeds: List[UInt64],
    fallback: List[Int64],
    sub_rows: Optional[List[Int64]] = None,
) raises -> List[Int]:
    """Runs one residual launch and returns the drawn token per row.

    With `sub_rows`, `proposal` holds a pool and each row names its row of it.
    """
    var proposal_rows = len(proposal) // d
    var probs_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    var proposal_host = ctx.enqueue_create_host_buffer[.float32](len(proposal))
    var seeds_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    var fallback_host = ctx.enqueue_create_host_buffer[.int64](rows)
    var sub_rows_host = ctx.enqueue_create_host_buffer[.int64](rows)
    for i in range(len(proposal)):
        proposal_host[i] = Float32(proposal[i])
    for row in range(rows):
        for col in range(d):
            probs_host[row * d + col] = Float32(probs[row * d + col])
        seeds_host[row] = seeds[row]
        fallback_host[row] = fallback[row]
        if case .some(sub_rows) = sub_rows:
            sub_rows_host[row] = sub_rows[row]

    var probs_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var proposal_dev = ctx.enqueue_create_buffer[.float32](len(proposal))
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var fallback_dev = ctx.enqueue_create_buffer[.int64](rows)
    var sub_rows_dev = ctx.enqueue_create_buffer[.int64](rows)
    var out_dev = ctx.enqueue_create_buffer[.int64](rows)
    ctx.enqueue_copy(probs_dev, probs_host)
    ctx.enqueue_copy(proposal_dev, proposal_host)
    ctx.enqueue_copy(seeds_dev, seeds_host)
    ctx.enqueue_copy(fallback_dev, fallback_host)
    ctx.enqueue_copy(sub_rows_dev, sub_rows_host)

    var seed_tile = (
        TileTensor(seeds_dev, row_major(rows)).as_unsafe_any_origin().as_imm()
    )
    var sub_rows_arg = Optional(
        TileTensor(sub_rows_dev, row_major(rows)).as_imm()
    )
    if not sub_rows:
        sub_rows_arg = None
    gumbel_sampling_fused_gpu[from_probs=False, subtract=True](
        ctx,
        TileTensor(probs_dev, row_major(rows, d)),
        TileTensor(out_dev, row_major(rows)),
        seed=seed_tile,
        sub=TileTensor(proposal_dev, row_major(proposal_rows, d))
        .as_unsafe_any_origin()
        .as_imm(),
        fallback=TileTensor(fallback_dev, row_major(rows))
        .as_unsafe_any_origin()
        .as_imm(),
        sub_rows=sub_rows_arg,
    )

    var out_host = ctx.enqueue_create_host_buffer[.int64](rows)
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var out = List[Int]()
    for row in range(rows):
        out.append(Int(out_host[row]))

    _ = probs_dev^
    _ = proposal_dev^
    _ = seeds_dev^
    _ = fallback_dev^
    _ = sub_rows_dev^
    _ = out_dev^
    return out^


def _draw_materialized_residual(
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    probs: List[Float64],
    proposal: List[Float64],
    seeds: List[UInt64],
    fallback: List[Int64],
) raises -> List[Int]:
    """Draws the same rows from a `relu(p - q)` written out to HBM first.

    This is the two-tensor reference the fused kernel has to reproduce: the
    residual is formed and clamped on the host (bit-identically to the
    subtract-then-clamp the kernel does in registers), then sampled through
    `from_probs`. A row whose `fallback` entry is non-negative subtracts a
    one-hot at that token instead of its proposal row.
    """
    var residual_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    var seeds_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    for row in range(rows):
        for col in range(d):
            var q = proposal[row * d + col]
            if fallback[row] >= 0:
                q = 1.0 if Int(fallback[row]) == col else 0.0
            var value = probs[row * d + col] - q
            residual_host[row * d + col] = Float32(max(value, 0.0))
        seeds_host[row] = seeds[row]

    var residual_dev = ctx.enqueue_create_buffer[.float32](rows * d)
    var seeds_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var out_dev = ctx.enqueue_create_buffer[.int64](rows)
    ctx.enqueue_copy(residual_dev, residual_host)
    ctx.enqueue_copy(seeds_dev, seeds_host)

    gumbel_sampling_fused_gpu[from_probs=True](
        ctx,
        TileTensor(residual_dev, row_major(rows, d)),
        TileTensor(out_dev, row_major(rows)),
        seed=TileTensor(seeds_dev, row_major(rows))
        .as_unsafe_any_origin()
        .as_imm(),
    )

    var out_host = ctx.enqueue_create_host_buffer[.int64](rows)
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var out = List[Int]()
    for row in range(rows):
        out.append(Int(out_host[row]))

    _ = residual_dev^
    _ = seeds_dev^
    _ = out_dev^
    return out^


def test_residual_matches_materialized(ctx: DeviceContext, d: Int) raises:
    """The fused draw equals sampling a materialized `relu(p - q)`.

    Both arms draw with the same per-row seed, so the only way to disagree
    is for the fused kernel to add noise in a different order or to form a
    different residual. This pins both: it is the value-level check that the
    RNG sequence and the arithmetic did not move. Odd `d` also covers the
    kernel's ragged tail, which loads the proposal one element at a time.
    """
    var rows = 64
    var probs = List[Float64]()
    var proposal = List[Float64]()
    var seeds = List[UInt64]()
    var fallback = List[Int64]()
    for row in range(rows):
        for col in range(d):
            var p = Float64((row * 8191 + col * 65537) % 1009) / 1009.0
            var q = Float64((row * 4099 + col * 8191) % 997) / 997.0
            # Both sides of the clamp: half the entries leave the proposal
            # heavier than the target, so the residual is zero there.
            probs.append(p if (row + col) % 3 != 0 else p * 0.25)
            proposal.append(q)
        seeds.append(UInt64(row * 104729 + 11))
        fallback.append(-1)

    var fused = _draw_residual(ctx, rows, d, probs, proposal, seeds, fallback)
    var reference = _draw_materialized_residual(
        ctx, rows, d, probs, proposal, seeds, fallback
    )
    for row in range(rows):
        assert_equal(
            fused[row],
            reference[row],
            String(t"d={d}, row={row}: fused {fused[row]} != {reference[row]}"),
        )


def test_residual_reads_pool_rows(ctx: DeviceContext, rows: Int, d: Int) raises:
    """A pooled draw subtracts the pool row each row names, or nothing.

    The pool holds the proposals in reverse order after a row no step row
    names, so a draw that read row `r` of the pool, or the unnamed row,
    subtracts another row's proposal and disagrees with the reference.
    """
    var probs = List[Float64]()
    var pool = List[Float64](length=(rows + 1) * d, fill=1.0)
    var proposal = List[Float64]()
    var seeds = List[UInt64]()
    var fallback = List[Int64]()
    var sub_rows = List[Int64]()
    for row in range(rows):
        # Every fourth row names no proposal and subtracts nothing.
        var named = row % 4 != 3
        for col in range(d):
            var q = Float64((row * 4099 + col * 8191) % 997) / 997.0
            probs.append(Float64((row * 8191 + col * 65537) % 1009) / 1009.0)
            pool[(rows - row) * d + col] = q
            proposal.append(q if named else 0.0)
        seeds.append(UInt64(row * 104729 + 11))
        fallback.append(-1)
        sub_rows.append(Int64(rows - row) if named else -1)

    var pooled = _draw_residual(
        ctx, rows, d, probs, pool, seeds, fallback, sub_rows^
    )
    var reference = _draw_materialized_residual(
        ctx, rows, d, probs, proposal, seeds, fallback
    )
    for row in range(rows):
        assert_equal(
            pooled[row],
            reference[row],
            String(
                t"d={d}, row={row}: pooled {pooled[row]} != {reference[row]}"
            ),
        )


def test_residual_fallback_subtracts_one_hot(ctx: DeviceContext) raises:
    """Rows with a fallback id subtract a one-hot at that token.

    A row that carries no proposal distribution has to lose exactly the
    token that was rejected. Splitting the batch between fallback rows and
    proposal rows checks that the per-row choice is honoured in one launch:
    a kernel that applied one of them to the whole batch fails on the other
    half. `d` is a multiple of the SIMD width so the fallback path runs on
    full chunks.
    """
    comptime d = 1024
    var rows = 48
    var probs = List[Float64]()
    var proposal = List[Float64]()
    var seeds = List[UInt64]()
    var fallback = List[Int64]()
    for row in range(rows):
        for col in range(d):
            probs.append(Float64((col * 37) % 101) / 101.0 + 0.001)
            proposal.append(Float64((col * 53) % 97) / 97.0)
        seeds.append(UInt64(row * 7919 + 3))
        # Every other row takes the one-hot branch, at a token that has
        # residual mass so the rejection is visible in the reference.
        fallback.append(Int64((row * 31) % d) if row % 2 == 0 else -1)

    var fused = _draw_residual(ctx, rows, d, probs, proposal, seeds, fallback)
    var reference = _draw_materialized_residual(
        ctx, rows, d, probs, proposal, seeds, fallback
    )
    for row in range(rows):
        assert_equal(
            fused[row],
            reference[row],
            String(t"row {row}: fused {fused[row]} != {reference[row]}"),
        )
    for row in range(0, rows, 2):
        assert_true(
            fused[row] >= 0 and fused[row] < d,
            String(t"row {row}: drew {fused[row]} outside the vocabulary"),
        )


def test_residual_frequencies_match_distribution(ctx: DeviceContext) raises:
    """Pooled draws follow `max(p - q, 0)`, not `p` and not `p - q`.

    A residual that forgets the clamp draws from the negative lobes too, and
    one that skips the subtract draws the target -- both land far outside
    the bound here, because the proposal is built to zero out different
    tokens than the target's head.
    """
    comptime d = 8
    var rows = 16384
    var target: List[Float64] = [
        0.30,
        0.20,
        0.15,
        0.12,
        0.10,
        0.08,
        0.04,
        0.01,
    ]
    var draft: List[Float64] = [
        0.02,
        0.02,
        0.02,
        0.02,
        0.42,
        0.30,
        0.15,
        0.05,
    ]

    var probs = List[Float64]()
    var proposal = List[Float64]()
    var seeds = List[UInt64]()
    var fallback = List[Int64]()
    for row in range(rows):
        for col in range(d):
            probs.append(target[col])
            proposal.append(draft[col])
        seeds.append(UInt64(row))
        fallback.append(-1)

    var out = _draw_residual(ctx, rows, d, probs, proposal, seeds, fallback)

    var counts = List[Int]()
    for _ in range(d):
        counts.append(0)
    for row in range(rows):
        counts[out[row]] += 1

    var residual = List[Float64]()
    var total = 0.0
    for col in range(d):
        residual.append(max(target[col] - draft[col], 0.0))
        total += residual[col]

    for col in range(d):
        var p = residual[col] / total
        var freq = Float64(counts[col]) / Float64(rows)
        var tol = 5.0 * sqrt(p * (1.0 - p) / Float64(rows)) + 1e-3
        assert_true(
            abs(freq - p) < tol,
            String(t"token {col}: frequency {freq} != {p} (tol {tol})"),
        )


def main() raises:
    with DeviceContext() as ctx:
        test_empty_batch(ctx)
        test_frequencies_match_distribution(ctx)
        test_residual_frequencies_match_distribution(ctx)
        test_residual_fallback_subtracts_one_hot(ctx)
        test_residual_reads_pool_rows(ctx, rows=40, d=1024)
        test_residual_reads_pool_rows(ctx, rows=40, d=2049)
        # Few enough rows of a wide enough vocabulary to split each one.
        test_residual_reads_pool_rows(ctx, rows=4, d=131073)
        # Even widths stay in full chunks; the odd ones take the ragged tail.
        test_residual_matches_materialized(ctx, d=1024)
        test_residual_matches_materialized(ctx, d=2049)
        test_zero_mass_never_wins(ctx, d=131)
        test_zero_mass_never_wins(ctx, d=1024)
        # Real Llama-3.1-8B vocabulary width.
        test_zero_mass_never_wins(ctx, d=128256)
        test_equal_seeds_share_noise(ctx)
        comptime if ctx.target.is_nvidia_gpu():
            test_seeds_from_pdl_predecessor(ctx)
            test_split_matches_single(ctx, rows=5, d=200064)
            test_split_matches_single(ctx, rows=5, d=200065)
            test_split_matches_single(ctx, rows=35, d=200064)
            test_split_matches_single(ctx, rows=35, d=200065)
            test_dispatch_split_matches_single(ctx)
        comptime if ctx.target.is_amd_gpu():
            test_split_matches_single(ctx, rows=32, d=200064)
            test_split_matches_single(ctx, rows=32, d=200065)
            test_split_matches_single(ctx, rows=96, d=200064)
            test_split_matches_single(ctx, rows=96, d=200065)
