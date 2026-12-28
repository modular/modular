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
"""Check the AMD dense MLA decode LSE against a float64 oracle, then use it.

* Kernel LSE: one decode launch over a padding-masked cache table must return
  `lse = log2(sum(exp2(s - m))) + m` per (token, head) -- the base-2 domain
  the AMD softmax runs in. Split-K writes the plane from its reducer instead,
  and `split_len_bound` lowers the length the partition heuristic sees.
* Context-parallel merge: decoding disjoint key slices on `d` ranks and
  combining them with `2**(lse_r - lse_max)` weights must reproduce a single
  launch over all keys -- the contract the decode-side DCP combine relies
  on. A token with no keys must come back with output 0 and LSE -inf.

`-D NUM_HEADS` sets the query heads per device (default 48, Kimi K3.1 decode
at TP16/DP2).
"""

from std.collections import List
from std.math import ceildiv, exp2, log2
from std.sys import get_defined_int
from std.testing import assert_true
from std.utils.numerics import nan

from max.gpu.host import DeviceContext, HostBuffer
from layout import Idx, TileTensor, row_major
from nn.attention.gpu.mla import AMDMLA, flare_mla_decoding
from nn.attention.mha_mask import PaddingMask
from nn.attention.mha_utils import MHAConfig, NonNullPointer

comptime num_heads = get_defined_int["NUM_HEADS", 48]()
comptime k_cache_dim = 576
comptime kv_latent_dim = 512
comptime num_keys = 512
comptime batch = 4
comptime scale = Float32(0.0625)
comptime log2e = 1.4426950408889634
# LSE and output values are order 10 and 1; bf16 inputs cost ~1e-2 there.
comptime tol = Float32(2e-2)
comptime neg_big = Float64(-1e30)
comptime out_plane = batch * num_heads * kv_latent_dim
comptime lse_plane = batch * num_heads


def _len(b: Int) -> Int:
    """Keys each token attends. 2 has none, 3 is short enough that
    page-interleaved ownership leaves all but one rank empty."""
    if b == 0:
        return num_keys
    if b == 1:
        return 300
    if b == 2:
        return 0
    return 17


def _mix(x: UInt64) -> UInt64:
    var z = x + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _unit(x: UInt64) -> Float32:
    """Maps a hash to [-1, 1)."""
    return Float32(Int(_mix(x) >> 40)) / Float32(1 << 23) - 1.0


def _host[dt: DType](ctx: DeviceContext, n: Int) raises -> HostBuffer[dt]:
    var buf = ctx.enqueue_create_host_buffer[dt](n)
    ctx.synchronize()
    return buf^


def _fill_q[dt: DType, S: Int = 1](mut q: HostBuffer[dt]):
    for i in range(batch * S * num_heads * k_cache_dim):
        # The rope tail is zero so the oracle can ignore it outright.
        var v = Float32(0)
        if i % k_cache_dim < kv_latent_dim:
            v = _unit(UInt64(i) + 7919)
        q[i] = v.cast[dt]()


def _fill_k[
    dt: DType
](mut k: HostBuffer[dt], rows: Int, pos: HostBuffer[.int32]):
    """Fills a `[batch, rows, k_cache_dim]` table; every batch slice is copied
    from the same `pos` list of key positions."""
    for b in range(batch):
        for t in range(rows):
            var p = UInt64(Int(pos[t]))
            for d in range(k_cache_dim):
                var v = Float32(0)
                if d < kv_latent_dim:
                    v = _unit(p * 1000003 + UInt64(d))
                k[(b * rows + t) * k_cache_dim + d] = v.cast[dt]()


def _valid(ctx: DeviceContext) raises -> HostBuffer[.uint32]:
    var valid = _host[.uint32](ctx, batch)
    for b in range(batch):
        valid[b] = UInt32(_len(b))
    return valid^


def _run[
    dt: DType, S: Int = 1
](
    ctx: DeviceContext,
    q: HostBuffer[dt],
    k: HostBuffer[dt],
    rows: Int,
    valid: HostBuffer[.uint32],
    num_partitions: Optional[Int],
    split_len_bound: Int,
    mut dst: HostBuffer[.float32],
    lse: HostBuffer[.float32],
) raises:
    """Runs one dense AMD MLA decode launch and copies back output and LSE."""
    comptime out_n = batch * S * num_heads * kv_latent_dim
    var q_dev = ctx.enqueue_create_buffer[dt](
        batch * S * num_heads * k_cache_dim
    )
    ctx.enqueue_copy(q_dev, q)
    var k_dev = ctx.enqueue_create_buffer[dt](batch * rows * k_cache_dim)
    ctx.enqueue_copy(k_dev, k)
    var out_dev = ctx.enqueue_create_buffer[.bfloat16](out_n)
    ctx.enqueue_memset(out_dev, 0)
    var lse_dev = ctx.enqueue_create_buffer[.float32](batch * S * num_heads)
    # Poisoned, so a row the kernel never writes cannot pass as -inf.
    ctx.enqueue_memset(lse_dev, 0)
    var valid_dev = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(valid_dev, valid)
    var scalar_args = ctx.enqueue_create_buffer[.int64](3)
    ctx.enqueue_memset(scalar_args, 0)

    var q_tt = TileTensor(
        q_dev, row_major(batch, Idx[S], Idx[num_heads], Idx[k_cache_dim])
    )
    var k_tt = TileTensor(
        k_dev, row_major(batch, rows, Idx[1], Idx[k_cache_dim])
    )
    var out_tt = TileTensor(
        out_dev, row_major(batch, Idx[S], Idx[num_heads], Idx[kv_latent_dim])
    )
    var valid_tt = TileTensor(valid_dev.unsafe_ptr(), row_major(batch))
    var scalar_args_tt = TileTensor(scalar_args.unsafe_ptr(), row_major[3]())

    flare_mla_decoding[
        config=MHAConfig[dt](num_heads, k_cache_dim),
        kernels=AMDMLA,
    ](
        out_tt,
        q_tt,
        k_tt,
        PaddingMask(valid_tt),
        scale,
        ctx,
        scalar_args_tt,
        num_partitions=num_partitions,
        lse_out=NonNullPointer[DType.float32](lse_dev),
        split_len_bound=split_len_bound,
    )
    ctx.synchronize()

    var out_words = _host[.bfloat16](ctx, out_n)
    ctx.enqueue_copy(out_words, out_dev)
    ctx.enqueue_copy(lse, lse_dev)
    ctx.synchronize()
    for i in range(out_n):
        dst[i] = Float32(out_words[i])
    _ = out_words^


def _oracle[
    dt: DType, S: Int = 1
](
    ctx: DeviceContext,
    q: HostBuffer[dt],
    k: HostBuffer[dt],
    rows: Int,
    valid: HostBuffer[.uint32],
    mut dst: HostBuffer[.float32],
    mut lse: HostBuffer[.float32],
) raises:
    """Float64 reference over the same rounded inputs, in the exp2 domain.

    `S` is the decode's query rows per request; at `S = 1` a row is a token.
    """
    var scores = _host[.float64](ctx, num_keys)
    for b in range(batch):
        var len = Int(valid[b])
        var k_base = b * rows * k_cache_dim
        for s in range(S):
            for h in range(num_heads):
                var q_base = ((b * S + s) * num_heads + h) * k_cache_dim
                var row = (b * S + s) * num_heads + h
                var out_base = row * kv_latent_dim
                var m = neg_big
                for t in range(len):
                    var dot = Float64(0)
                    for d in range(kv_latent_dim):
                        dot += Float64(q[q_base + d]) * Float64(
                            k[k_base + t * k_cache_dim + d]
                        )
                    var score = dot * Float64(scale) * log2e
                    scores[t] = score
                    m = max(m, score)
                if len == 0:
                    # Nothing to attend to: LSE is -inf, the output stays 0.
                    lse[row] = Float32(neg_big)
                    for d in range(kv_latent_dim):
                        dst[out_base + d] = 0
                    continue
                var total = Float64(0)
                for t in range(len):
                    total += exp2(scores[t] - m)
                lse[row] = Float32(m + log2(total))
                for d in range(kv_latent_dim):
                    var acc = Float64(0)
                    for t in range(len):
                        acc += exp2(scores[t] - m) * Float64(
                            k[k_base + t * k_cache_dim + d]
                        )
                    dst[out_base + d] = Float32(acc / total)
    _ = scores^


def _compare[
    is_lse: Bool = False,
](
    label: String,
    got: HostBuffer[.float32],
    want: HostBuffer[.float32],
    n: Int,
) raises:
    var worst = Float32(0)
    var at = 0
    for i in range(n):
        var a = got[i]
        var e = want[i]
        # Reject a non-finite diff per element. The fold below keeps `d`
        # whenever it is not smaller than `worst`, and every comparison with a
        # NaN is false, so a NaN diff followed by a finite one would be
        # overwritten and the check would pass.
        assert_true(
            a == a and e == e,
            label
            + ": non-finite value at "
            + String(i)
            + " (got "
            + String(a)
            + ", want "
            + String(e)
            + ")",
        )
        comptime if is_lse:
            # An empty token: both planes must sit below any real LSE.
            comptime empty_lse = Float32(-1e29)
            if a < empty_lse or e < empty_lse:
                assert_true(
                    a < empty_lse and e < empty_lse,
                    label + ": one side is finite at " + String(i),
                )
                continue
        var d = abs(a - e)
        # Written so a NaN on either side becomes the worst diff and fails.
        if not (d <= worst):
            worst = d
            at = i
    assert_true(
        worst <= tol,
        label
        + ": max |diff| "
        + String(worst)
        + " at "
        + String(at)
        + " (got "
        + String(got[at])
        + ", want "
        + String(want[at])
        + ")",
    )
    print("# ", label, " ok, max |diff| ", worst)


def _check_lse(
    label: String, got: HostBuffer[.float32], want: HostBuffer[.float32], n: Int
) raises:
    _compare[is_lse=True](label, got, want, n)


def _nan_cannot_pass(ctx: DeviceContext) raises:
    """A NaN in any slot fails the comparison, not only one in the last.

    `got = [NaN, 0]` against an all-zero reference is the shape that used to
    pass: the NaN diff was overwritten by the finite one before the check.
    """
    var got = _host[.float32](ctx, 2)
    var want = _host[.float32](ctx, 2)
    got[0] = nan[.float32]()
    got[1] = Float32(0)
    want[0] = Float32(0)
    want[1] = Float32(0)
    var fired = False
    try:
        _compare("nan control", got, want, 2)
    except:
        fired = True
    assert_true(fired, "the LSE oracle accepted a NaN at a non-final slot")
    _ = got^
    _ = want^


def _case[
    dt: DType, S: Int = 1
](
    ctx: DeviceContext,
    num_partitions: Optional[Int],
    split_len_bound: Int,
) raises:
    """One full-cache launch against the oracle."""
    comptime out_n = batch * S * num_heads * kv_latent_dim
    comptime lse_n = batch * S * num_heads
    var q = _host[dt](ctx, batch * S * num_heads * k_cache_dim)
    _fill_q[dt, S](q)
    var pos = _host[.int32](ctx, num_keys)
    for t in range(num_keys):
        pos[t] = Int32(t)
    var k = _host[dt](ctx, batch * num_keys * k_cache_dim)
    _fill_k[dt](k, num_keys, pos)
    var valid = _valid(ctx)
    var out = _host[.float32](ctx, out_n)
    var lse = _host[.float32](ctx, lse_n)
    var ref_out = _host[.float32](ctx, out_n)
    var ref_lse = _host[.float32](ctx, lse_n)
    _oracle[dt, S](ctx, q, k, num_keys, valid, ref_out, ref_lse)
    _run[dt, S](
        ctx, q, k, num_keys, valid, num_partitions, split_len_bound, out, lse
    )
    var np_label = "heuristic"
    if num_partitions.or_else(0) != 0:
        np_label = String(num_partitions.value())
    var label = (
        "dense "
        + String(dt)
        + " S="
        + String(S)
        + " np="
        + np_label
        + " bound="
        + String(split_len_bound)
    )
    _check_lse(label + " lse", lse, ref_lse, lse_n)
    _compare(label + " ou", out, ref_out, out_n)
    _ = q^
    _ = pos^
    _ = k^
    _ = valid^
    _ = out^
    _ = lse^
    _ = ref_out^
    _ = ref_lse^


def _context_parallel[
    dt: DType, d: Int, interleave: Int
](ctx: DeviceContext) raises:
    """Splits the key table across `d` ranks and checks the merge property."""
    comptime rows = ceildiv(num_keys, d) + interleave
    var q = _host[dt](ctx, batch * num_heads * k_cache_dim)
    _fill_q[dt](q)
    var full_pos = _host[.int32](ctx, num_keys)
    for t in range(num_keys):
        full_pos[t] = Int32(t)
    var full_k = _host[dt](ctx, batch * num_keys * k_cache_dim)
    _fill_k[dt](full_k, num_keys, full_pos)
    var valid = _valid(ctx)
    var full_out = _host[.float32](ctx, out_plane)
    var full_lse = _host[.float32](ctx, lse_plane)
    _run[dt](ctx, q, full_k, num_keys, valid, None, 0, full_out, full_lse)

    var outs = List[HostBuffer[.float32]]()
    var lses = List[HostBuffer[.float32]]()
    for r in range(d):
        # This rank owns the positions in its interleave block.
        var pos = _host[.int32](ctx, rows)
        var owned = 0
        for p in range(num_keys):
            if (p // interleave) % d == r:
                pos[owned] = Int32(p)
                owned += 1
        for t in range(owned, rows):
            pos[t] = Int32(0)
        var k = _host[dt](ctx, batch * rows * k_cache_dim)
        _fill_k[dt](k, rows, pos)
        var rank_valid = _host[.uint32](ctx, batch)
        for b in range(batch):
            # Only this rank's own positions count; the tail of `pos` is
            # filler that keeps the table's static width.
            var n = 0
            for t in range(owned):
                if Int(pos[t]) < _len(b):
                    n += 1
            rank_valid[b] = UInt32(n)
        var out = _host[.float32](ctx, out_plane)
        var lse = _host[.float32](ctx, lse_plane)
        _run[dt](ctx, q, k, rows, rank_valid, None, 0, out, lse)
        outs.append(out^)
        lses.append(lse^)
        _ = pos^
        _ = k^
        _ = rank_valid^

    # Merge `2**(lse_r - lse_max)`-weighted outputs and compare with the one
    # launch over every key.
    var merged_out = _host[.float32](ctx, out_plane)
    var merged_lse = _host[.float32](ctx, lse_plane)
    for b in range(batch):
        for h in range(num_heads):
            var row = b * num_heads + h
            var out_base = row * kv_latent_dim
            if _len(b) == 0:
                # Every rank is empty here, so -inf - -inf is not defined:
                # the merge is 0 and -inf by the same argument as one launch.
                merged_lse[row] = Float32(neg_big)
                for i in range(kv_latent_dim):
                    merged_out[out_base + i] = 0
                continue
            var m = neg_big
            for r in range(d):
                m = max(m, Float64(lses[r][row]))
            for i in range(kv_latent_dim):
                merged_out[out_base + i] = 0
            var total = Float64(0)
            for r in range(d):
                var w = exp2(Float64(lses[r][row]) - m)
                total += w
                for i in range(kv_latent_dim):
                    var prev = Float64(merged_out[out_base + i])
                    merged_out[out_base + i] = Float32(
                        prev + w * Float64(outs[r][out_base + i])
                    )
            for i in range(kv_latent_dim):
                merged_out[out_base + i] = Float32(
                    Float64(merged_out[out_base + i]) / total
                )
            merged_lse[row] = Float32(m + log2(total))
    var label = (
        "cp "
        + String(dt)
        + " d="
        + String(d)
        + " interleave="
        + String(interleave)
    )
    _check_lse(label + " lse", merged_lse, full_lse, lse_plane)
    _compare(label + " ou", merged_out, full_out, out_plane)
    _ = q^
    _ = full_pos^
    _ = full_k^
    _ = valid^
    _ = full_out^
    _ = full_lse^
    _ = merged_out^
    _ = merged_lse^


def main() raises:
    with DeviceContext() as ctx:
        # The oracle's own guard: a NaN diff in a non-final slot must fail.
        _nan_cannot_pass(ctx)
        # Kernel-written LSE, the split-K reducer's, and the partition
        # heuristic with a bound that moves the split without changing what
        # the kernel must return.
        _case[DType.bfloat16](ctx, 1, 0)
        _case[DType.bfloat16](ctx, 4, 0)
        _case[DType.bfloat16](ctx, None, 64)
        _case[DType.float8_e4m3fn](ctx, 1, 0)

        # The DCP merge property at the dense entry.
        _context_parallel[DType.bfloat16, 2, 1](ctx)
