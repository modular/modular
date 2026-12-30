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
"""`dragonfly.vocab_shard_argmax` + `dragonfly.pick_greedy_token` against a host argmax
over the whole row.

One device plays every rank: each rank's shard of a `[batch, vocab]` fp16 row
runs through the shard kernel into that rank's 32 key rows, as the allgather
would stack them, then the pick runs over all of them. The token must be the
row's argmax with ties to the smallest index, and each rank's logits copy must
equal its shard.
"""

from std.math import isnan, nan
from std.sys import exit
from extensibility import Input, Output, Tensor
from layout.coord import Coord, CoordLike, DynamicCoord
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from builtin_kernels.qaic.greedy_tail import (
    GREEDY_KEY_ROW_ALIGN,
    PickGreedyTokenOp,
    VocabShardArgmaxOp,
    pick_greedy_token_kernel,
    vocab_shard_argmax_kernel,
)

comptime NUM_CORES = DRAGONFLY_NUM_CORES
comptime KEY_ROWS = 2 * GREEDY_KEY_ROW_ALIGN
"""More rows than any batch below, so the zeroed tail is exercised."""


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_unit(mut self) -> Float32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return Float32(self.s) * Float32(2.3283064e-10)


def _greedy_on_device(
    logits_host: Pointer[Float16, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    ranks: Int,
    out_ids: Pointer[Int64, MutUnsafeAnyOrigin],
) raises -> Bool:
    """Runs the shard kernel per rank and the pick; returns whether every
    rank's logits copy matched its shard."""
    var shard = (vocab + ranks - 1) // ranks
    var copies_ok = True
    with DeviceContext.qaic() as ctx:
        var keys = ctx.enqueue_create_buffer[DType.uint64](ranks * KEY_ROWS)
        var ids = ctx.enqueue_create_buffer[DType.int64](batch)
        var scratch = ctx.enqueue_create_buffer[DType.uint64](
            batch * NUM_CORES * 4
        )
        var shard_fn = ctx.compile_function[
            vocab_shard_argmax_kernel[dtype=DType.float16, num_cores=NUM_CORES]
        ]()
        for r in range(ranks):
            var lo = r * shard
            var cols = min(shard, vocab - lo)
            var shard_host = List(length=batch * cols, fill=Float16(0))
            for b in range(batch):
                for j in range(cols):
                    shard_host[b * cols + j] = logits_host.unsafe_offset(
                        b * vocab + lo + j
                    )[]
            var shard_dev = ctx.enqueue_create_buffer[DType.float16](
                batch * cols
            )
            var copy_dev = ctx.enqueue_create_buffer[DType.float16](
                batch * cols
            )
            ctx.enqueue_copy(shard_dev, shard_host)
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                shard_fn,
                keys.unsafe_ptr()
                .unsafe_offset(r * KEY_ROWS)
                .as_unsafe_any_origin(),
                copy_dev.unsafe_ptr().as_unsafe_any_origin(),
                shard_dev.unsafe_ptr().as_unsafe_any_origin(),
                scratch.unsafe_ptr().as_unsafe_any_origin(),
                batch,
                KEY_ROWS,
                cols,
                lo,
                vocab,
            )
            var copy_host = List(length=batch * cols, fill=Float16(0))
            ctx.enqueue_copy(copy_host, copy_dev)
            ctx.synchronize()
            for i in range(batch * cols):
                # Bits, since a NaN never equals itself.
                if copy_host[i].to_bits() != shard_host[i].to_bits():
                    copies_ok = False
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            ctx.compile_function[pick_greedy_token_kernel](),
            ids.unsafe_ptr().as_unsafe_any_origin(),
            keys.unsafe_ptr().as_unsafe_any_origin(),
            ranks,
            KEY_ROWS,
            batch,
        )
        ctx.enqueue_copy(out_ids, ids)
        ctx.synchronize()
        _ = scratch
    return copies_ok


def _host_argmax(
    row: Pointer[Float16, MutUnsafeAnyOrigin], vocab: Int
) -> Int64:
    """The first index of the largest value; a NaN never wins, and a row of
    NaNs gives 0, as in the stock argmax."""
    var best = 0
    for j in range(1, vocab):
        var v = row.unsafe_offset(j)[]
        var b = row.unsafe_offset(best)[]
        if not isnan(v) and (isnan(b) or Float32(v) > Float32(b)):
            best = j
    return Int64(best)


def check(
    label: String,
    batch: Int,
    vocab: Int,
    ranks: Int,
    hot: List[Int],
    nans: ImmSpan[Int, _] = ImmSpan[Int, ImmStaticOrigin](),
    hot_value: Float16 = 12.0,
    neg_zeros: ImmSpan[Int, _] = ImmSpan[Int, ImmStaticOrigin](),
) raises -> Bool:
    """Random rows (or, with `hot`, the max placed at those indices of every
    row, all else lower), with a NaN at every index in `nans` and -0.0 at every
    index in `neg_zeros`, through the shard kernels and the pick."""
    print("==", label, " batch=", batch, " vocab=", vocab, " ranks=", ranks)
    var logits = List(length=batch * vocab, fill=Float16(0))
    var rng = Rng(s=UInt32(0x7A11CAFE))
    for i in range(batch * vocab):
        var v = (rng.next_unit() - Float32(0.5)) * Float32(16.0)
        if len(hot) > 0:
            v = -rng.next_unit() * Float32(8.0)
        logits[i] = v.cast[DType.float16]()
    for b in range(batch):
        for p in hot:
            logits[b * vocab + p] = hot_value
        for p in nans:
            logits[b * vocab + p] = nan[DType.float16]()
        for p in neg_zeros:
            logits[b * vocab + p] = -Float16(0)
    var ids = List(length=batch, fill=Int64(0))
    var copies_ok = _greedy_on_device(
        logits.unsafe_ptr(),
        batch,
        vocab,
        ranks,
        ids.unsafe_ptr(),
    )
    var passed = copies_ok
    if not copies_ok:
        print("  logits copy differs from its shard")
    for b in range(batch):
        var want = _host_argmax(
            logits.unsafe_ptr().unsafe_offset(b * vocab), vocab
        )
        if ids[b] != want:
            print("  row", b, " want", want, " got", ids[b])
            passed = False
    print("  ->", "PASS" if passed else "FAIL")
    return passed


@fieldwise_init
struct _Operand[elem_dtype: DType, n: Int](Input, Output, Tensor):
    """An operand as far as an op's `execute_configuration` reads it."""

    comptime dtype: DType = Self.elem_dtype
    comptime rank: Int = Self.n
    comptime _shape_types = TypeList.Splat[
        Trait=CoordLike, Self.n, Scalar[.int]
    ]()
    comptime __shape_types = Self._shape_types.values

    var dims: DynamicCoord[.int, Self.n]

    def shape(self) -> Coord[*Self._shape_types]:
        return self.dims


def check_launch_cores(batch: Int, want_cores: Int) raises -> Bool:
    """The cores both ops launch on for `batch` rows (an idle replica has
    none, and its ops launch nothing)."""
    print("== launch config  batch=", batch)
    comptime vocab = 4096
    comptime ranks = 4
    var keys = _Operand[DType.float16, 2](DynamicCoord[.int, 2](KEY_ROWS, 4))
    var logits = _Operand[DType.float16, 2](DynamicCoord[.int, 2](batch, vocab))
    var argmax = VocabShardArgmaxOp.execute_configuration(
        keys, logits, logits, Int64(0), Int64(vocab)
    )
    var stacked = _Operand[DType.float16, 2](
        DynamicCoord[.int, 2](ranks * KEY_ROWS, 4)
    )
    var ids = _Operand[DType.int64, 1](DynamicCoord[.int, 1](batch))
    var pick = PickGreedyTokenOp.execute_configuration(
        ids, stacked, Int64(ranks)
    )
    var got = (
        Int(argmax.get_grid_dim().x()),
        Int(pick.get_grid_dim().x()),
    )
    var passed = got[0] == want_cores and got[1] == min(want_cores, 1)
    print("  cores", got[0], got[1], " ->", "PASS" if passed else "FAIL")
    return passed


def main() raises:
    var results = [
        # An idle data-parallel replica's ops launch on no core.
        check_launch_cores(0, 0),
        check_launch_cores(1, NUM_CORES),
        check("random", 1, 262144, 4, []),
        check("random-batch", 3, 262144, 4, []),
        # Uneven shards: the last rank holds fewer columns.
        check("random-ragged", 2, 65543, 4, []),
        # The same max on two ranks: the smaller index wins across ranks.
        check("tie-across-ranks", 1, 262144, 4, [196608, 65536]),
        check("first-of-shard", 1, 262144, 4, [131072]),
        check("last-of-vocab", 1, 262144, 4, [262143]),
        check("single-rank", 2, 4099, 1, [4098]),
        # NaNs on the rank of the max and on other ranks: none wins.
        check("nan-around-max", 2, 262144, 4, [131080], [5, 131072, 196610]),
        check("all-nan", 1, 65543, 4, [], [i for i in range(65543)]),
        # At vocab 5000 on one rank, index 70 is in a scalar tail and 100 in
        # a vector body. Equal fp16 maxima there tie, so the smaller index wins.
        check("tie-tail-vs-vector", 1, 5000, 1, [100, 70], hot_value=30.0),
        # -0.0 and +0.0 are the same maximum, in a tail against a vector body
        # and across ranks.
        check(
            "signed-zero-tail", 1, 5000, 1, [100], hot_value=0.0, neg_zeros=[70]
        ),
        check(
            "signed-zero-ranks",
            1,
            262144,
            4,
            [196608],
            hot_value=0.0,
            neg_zeros=[65536],
        ),
    ]
    var all_ok = True
    for r in results:
        if not r:
            all_ok = False
    print("==== summary ====")
    print("  all:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
