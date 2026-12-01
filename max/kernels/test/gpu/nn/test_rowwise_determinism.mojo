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
"""Run-to-run byte-determinism gate for Row-API rowwise ops.

Launches the same op on the same device input N times and requires all N
outputs to be byte-identical and NaN-free. This catches execution-order
nondeterminism in the block-tier cross-thread combines — the class behind
the Metal layer_norm regression introduced by #90697: the trailing
shared-memory broadcast read in a block reduce is not ordered against the
next combine's first store, so a block that grid-strides several rows
races its own shared-memory strip across row iterations.

The bodies here cover both cross-thread combine implementations every
Row-routed op shares: a `Welford` fold, as a generated layer_norm's,
exercises `BlockReducer.generic` (Welford has no hardware reduce),
row_mean_of_squares exercises `block.sum` (`_block_reduce_with_padding`),
and a small softmax body (`_rowwise_softmax`) runs two dependent combines
per row (`block.max`, then `block.sum`). Other Row bodies (rms_norm,
reduce_min_and_max, arg_max/arg_min) combine through the same two
primitives.

Failure polarity, measured on an Apple M5 before the fix (each probe =
8 launches in one process): layer_norm fp32 4096x3072 diverged 8/8
launches in two independent processes; rms_norm fp32 diverged 6/8 and
bf16 8/8; the bf16 layer_norm divergence is intermittent (7/8 distinct
in one process, stable in another) — the race window narrows with
per-thread tile count, so the fp32 configs are the reliable canaries.
Divergence onset tracks rows per block (the grid caps at
sm_count * 32 = 320 blocks on M5): 320- and 512-row shapes never
diverged in 8-launch samples, 1024 rows diverged 5/8, 2048 and 4096
rows 8/8.

Run locally on any GPU machine, including any Apple-silicon Mac:

    ./bazelw test //max/kernels/test/gpu/nn:test_rowwise_determinism.mojo.test
"""

from std.math import isnan, rsqrt
from std.sys import align_of, size_of

from max.gpu.host import DeviceContext, HostBuffer
from layout import Coord, TileTensor, row_major
from nn.normalization import *
from algorithm import rowwise
from builtin_kernels.monoids import Welford
from builtin_kernels.rowwise_normalization import row_mean_of_squares
from builtin_primitives.primitives import _rowwise
from _rowwise_softmax import softmax
from std.utils.coord import ComptimeInt, DynamicCoord
from std.utils.index import Index

comptime _NUM_RUNS = 8


def _fill_pseudorandom[dtype: DType](buf: HostBuffer[dtype], n: Int):
    """Fills with a deterministic LCG stream in [-1, 1)."""
    var state = UInt64(0x9E3779B97F4A7C15)
    for i in range(n):
        state = state * 6364136223846793005 + 1442695040888963407
        var u = (state >> 33) % 65536
        buf[i] = ((Float64(Int(u)) / 32768.0) - 1.0).cast[dtype]()


def _fnv1a64[dtype: DType](buf: HostBuffer[dtype], n: Int) -> UInt64:
    """FNV-1a over the buffer's raw bytes."""
    var ptr = buf.unsafe_ptr().unsafe_bitcast[UInt8]()
    var h = UInt64(0xCBF29CE484222325)
    for i in range(n * size_of[dtype]()):
        h = (h ^ UInt64(Int(ptr[i]))) * UInt64(0x100000001B3)
    return h


def _count_nans[dtype: DType](buf: HostBuffer[dtype], n: Int) -> Int:
    var count = 0
    for i in range(n):
        if isnan(buf[i]):
            count += 1
    return count


def _verdict(hashes: List[UInt64], nans: Int) -> Bool:
    var all_equal = True
    for r in range(len(hashes)):
        if hashes[r] != hashes[0]:
            all_equal = False
    if not all_equal or nans != 0:
        for r in range(len(hashes)):
            print("  run", r, "hash", hashes[r])
    print("  nans:", nans, "| byte-identical:", all_equal)
    return all_equal and nans == 0


def _probe_welford[
    dtype: DType, rows: Int, cols: Int
](ctx: DeviceContext) raises -> Bool:
    """Runs a layer_norm-shaped body, a `Welford` fold and then a normalizing
    write, N times on identical input; returns True when all N outputs are
    byte-identical and NaN-free."""
    print("== welford", dtype, rows, "x", cols)
    comptime accum = DType.float32

    var in_h = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    var out_h = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    ctx.synchronize()

    _fill_pseudorandom(in_h, rows * cols)

    var in_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    var out_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    ctx.enqueue_copy(in_d, in_h)

    var shape = (rows, cols)
    var in_buf = TileTensor(in_d, row_major(Coord(shape)))
    var out_buf = TileTensor(out_d, row_major(Coord(shape)))

    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var in_buf, var out_buf
    }:
        comptime row_rank = row_coords.rank

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var in_buf} -> SIMD[
            dtype, width
        ]:
            return in_buf.load[
                width=width, alignment=alignment * align_of[dtype]()
            ](idx)

        var row = rowwise.Row[
            params, accum, dtype, 1, row_rank, keep_tile=True
        ](row_coords, ComptimeInt[cols](), ctx_p, load)

        @inline(.always)
        def cast_to_accum[
            width: Int
        ](
            tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
        ) {} -> SIMD[accum, width]:
            return tile.cast[accum]()

        var stats = row.reduce[Welford[accum, params.simd_width]](
            cast_to_accum, load
        )
        var mean = stats.mean
        var inv = rsqrt(stats.M2 / stats.count + 1e-5)

        @inline(.always)
        def write[
            width: Int
        ](tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var mean, var inv, var out_buf, var ctx_p
        }:
            comptime alignment = ctx_p.element_alignment[dtype, width]()
            var normed = (tile.cast[accum]() - mean.slice[width]()) * inv.slice[
                width
            ]()
            out_buf.store[alignment=alignment * align_of[dtype]()](
                idx, normed.cast[dtype]()
            )

        row.elementwise(write, load)

    var hashes = List[UInt64]()
    var nans = 0
    for _run in range(_NUM_RUNS):
        ctx.enqueue_memset(out_d, Scalar[dtype](0))
        _rowwise[
            Welford[accum, 1],
            dtype,
            accum,
            axis=1,
            num_phases=2,
            computationally_expensive=True,
            dtype_size=0,
        ](body, Coord(shape), ctx)
        ctx.enqueue_copy(out_h, out_d)
        ctx.synchronize()
        hashes.append(_fnv1a64(out_h, rows * cols))
        nans += _count_nans(out_h, rows * cols)

    _ = in_buf
    _ = out_buf
    _ = in_d^
    _ = out_d^
    return _verdict(hashes, nans)


def _probe_row_mean_of_squares[
    dtype: DType, rows: Int, cols: Int
](ctx: DeviceContext) raises -> Bool:
    """Runs row_mean_of_squares N times on identical input; returns True when
    all N outputs are byte-identical and NaN-free."""
    print("== row_mean_of_squares", dtype, rows, "x", cols)

    var in_h = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    var out_h = ctx.enqueue_create_host_buffer[dtype](rows)
    ctx.synchronize()

    _fill_pseudorandom(in_h, rows * cols)

    var in_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    var out_d = ctx.enqueue_create_buffer[dtype](rows)
    ctx.enqueue_copy(in_d, in_h)

    var shape = (rows, cols)
    var in_buf = TileTensor(in_d, row_major(Coord(shape)))
    var out_buf = TileTensor(out_d, row_major(Coord(Index(rows, 1))))

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var in_buf} -> SIMD[dtype, width]:
        return in_buf.load[
            width=width, alignment=alignment * align_of[dtype]()
        ](coords)

    @inline(.always)
    def output_fn[
        width: SIMDLength
    ](coords: Coord, val: SIMD[dtype, width]) {var out_buf} -> None:
        out_buf.store((Int(coords[0]), 0), val)

    var hashes = List[UInt64]()
    var nans = 0
    for _run in range(_NUM_RUNS):
        ctx.enqueue_memset(out_d, Scalar[dtype](0))
        row_mean_of_squares[dtype, dtype, 2](
            input_fn, output_fn, Coord(shape), ctx
        )
        ctx.enqueue_copy(out_h, out_d)
        ctx.synchronize()
        hashes.append(_fnv1a64(out_h, rows))
        nans += _count_nans(out_h, rows)

    _ = in_buf
    _ = in_d^
    _ = out_d^
    return _verdict(hashes, nans)


def _probe_softmax[
    dtype: DType, rows: Int, cols: Int
](ctx: DeviceContext) raises -> Bool:
    """Runs the softmax body N times on identical input; returns True when all
    N outputs are byte-identical and NaN-free."""
    print("== softmax", dtype, rows, "x", cols)

    var in_h = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    var out_h = ctx.enqueue_create_host_buffer[dtype](rows * cols)
    ctx.synchronize()

    _fill_pseudorandom(in_h, rows * cols)

    var in_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    var out_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    ctx.enqueue_copy(in_d, in_h)

    var shape = (rows, cols)
    var in_buf = TileTensor(in_d, row_major(Coord(shape)))
    var out_buf = TileTensor(out_d, row_major(Coord(shape)))

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var in_buf} -> SIMD[dtype, width]:
        return in_buf.load[
            width=width, alignment=alignment * align_of[dtype]()
        ](coords)

    @inline(.always)
    def output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var out_buf}:
        out_buf.store[alignment=alignment * align_of[dtype]()](coords, val)

    var hashes = List[UInt64]()
    var nans = 0
    for _run in range(_NUM_RUNS):
        ctx.enqueue_memset(out_d, Scalar[dtype](0))
        softmax[dtype](
            input_fn, output_fn, Coord(shape), ComptimeInt[cols](), ctx
        )
        ctx.enqueue_copy(out_h, out_d)
        ctx.synchronize()
        hashes.append(_fnv1a64(out_h, rows * cols))
        nans += _count_nans(out_h, rows * cols)

    _ = in_buf
    _ = in_d^
    _ = out_d^
    return _verdict(hashes, nans)


def main() raises:
    with DeviceContext() as ctx:
        var ok = True
        # Block tier through BlockReducer.generic (Welford, as a generated
        # layer_norm folds). fp32 is the reliable canary on Metal; bf16's
        # window is intermittent. The 4096-row shapes put ~13 rows on each
        # block at a 320-block grid, which is where the pre-fix race
        # manifested.
        ok &= _probe_welford[.float32, 4096, 3072](ctx)
        ok &= _probe_welford[.bfloat16, 4096, 3072](ctx)
        # Warp tier (register-only combine, no shared memory): guards
        # tier-selection changes.
        ok &= _probe_welford[.bfloat16, 512, 1024](ctx)
        # Block tier through the hardware reduce (block.sum).
        ok &= _probe_row_mean_of_squares[.float32, 4096, 3072](ctx)
        ok &= _probe_row_mean_of_squares[.bfloat16, 4096, 3072](ctx)
        # Two dependent combines per row (block.max, then block.sum).
        ok &= _probe_softmax[.float32, 4096, 3072](ctx)
        ok &= _probe_softmax[.bfloat16, 4096, 3072](ctx)
        if not ok:
            raise Error(
                "run-to-run nondeterminism (or NaNs) detected; see the"
                " per-run hashes above"
            )
        print("DETERMINISM: PASS")
