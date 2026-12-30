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

"""The folded absorbed-query launch of the SM100 sparse MLA decode (B200).

`mla_decode_branch_bf16` over an FP8 latent cache stages the query as FP8. By
default one launch stores the new latent rows, projects each head's nope query
through `w_uk` and rotates its rope query. With `fused_absorb=False` it runs the
RoPE launch and the W_UK batched matmul instead. Both runs see the same cache,
query, weights and selection, so:

- the cache bytes after the step are identical, and
- the output and the LSE agree to the FP8 rounding of the staged query. The
  projection sums the contraction in another order, so a staged value can land
  one e4m3 step away on rare elements; the test counts them and bounds them.

With SSMax operands the same launch also scales the query. The scale must not
change a bit against a query that was multiplied by the factor beforehand: the
fold runs the graph multiply's bf16 rounding chain before the projection and
before the rope rotation. The test runs the unscaled query with the operands
and a host-scaled query without them, and requires identical cache bytes,
output and LSE. `_ssmax_scale_q`, the route for a query that cannot take the
fold, must match the host chain bit for bit too.
"""

from std.math import ceildiv, gcd, log
from std.memory import bitcast
from std.testing import assert_almost_equal, assert_equal, assert_true
from std.utils.numerics import isinf, isnan

from internal_utils.fp8_utils import cast_saturating
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import (
    ComptimeInt,
    Coord,
    Idx,
    RowMajorLayout,
    TileTensor,
    row_major,
)
from max.gpu import *
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import _is_sm10x_gpu
from nn.attention.gpu.mla_graph import (
    SM100MLAGraph,
    _ssmax_scale_q,
    mla_decode_branch_bf16,
)
from nn.attention.gpu.nvidia.sm100.mla_decode_dispatch import (
    compute_mla_dispatch_scalars,
)
from nn.attention.mha_utils import NonNullPointer, maybe_null_pointer

comptime LATENT = 512
comptime ROPE = 64
comptime Q_DEPTH = LATENT + ROPE
comptime NOPE = 128
comptime B_Q_DEPTH = NOPE + ROPE
comptime V_HEAD = 128
comptime PAGE_SIZE = 128
comptime TOPK = 32
comptime SCALE = Float32(0.125)


def _coprime_multiplier(n: Int) -> Int:
    for m in [7, 11, 13, 17, 19, 23, 29, 31]:
        if gcd(m, n) == 1:
            return m
    return 1


def _cache_pattern(i: Int) -> Scalar[DType.float8_e4m3fn]:
    return cast_saturating[DType.float8_e4m3fn](Float32((i % 37) - 18) * 0.125)


def _q(i: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((i % 97) - 48) * 0.02)


def _ssmax_s(head: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((head % 7) - 3) * 0.05)


def _ssmax_b(head: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](0.8 + Float32(head % 5) * 0.07)


def _ssmax_log(pos: Int) -> Scalar[DType.bfloat16]:
    """`log(pos + 1)` taken in float32 and rounded to bf16, as the graph does.
    """
    return log(Float32(pos + 1)).cast[DType.bfloat16]()


def _ssmax_scale_host(
    q: Scalar[DType.bfloat16],
    log_pos: Scalar[DType.bfloat16],
    s: Scalar[DType.bfloat16],
    b: Scalar[DType.bfloat16],
) -> Scalar[DType.bfloat16]:
    """`q * factor`, the graph's `scale_by_log` with its multiply-add fused."""
    comptime f32 = DType.float32
    comptime bf16 = DType.bfloat16
    var factor = (log_pos.cast[f32]() * s.cast[f32]() + b.cast[f32]()).cast[
        bf16
    ]()
    return (q.cast[f32]() * factor.cast[f32]()).cast[bf16]()


def _w_uk(i: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((i % 29) - 14) * 0.01)


def _w_uv(i: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((i % 23) - 11) * 0.01)


def _run_branch[
    heads: Int, fused: Bool, ssmax_mode: Int = 0
](
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    mut blocks_out: List[UInt8],
    mut out_out: List[Float32],
    mut lse_out: List[Float32],
) raises:
    """Runs `mla_decode_branch_bf16` once over an FP8 cache.

    `ssmax_mode` 0 runs the query as is, 1 scales it on the host first, and 2
    hands the unscaled query and the SSMax operands to the branch.

    Returns the cache bytes after the step, the output
    (`[tokens, heads, V_HEAD]`) and the LSE (`[tokens, heads]`).
    """
    comptime fp8 = DType.float8_e4m3fn
    comptime bf16 = DType.bfloat16
    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=Q_DEPTH, is_mla=True
    )
    var batch_size = len(seq_lens)
    var q_max = 0
    var total = 0
    for s in seq_lens:
        q_max = max(q_max, s)
        total += s
    var num_keys = cache_len + q_max
    var pages = ceildiv(num_keys, PAGE_SIZE)
    var block_elems = batch_size * pages * PAGE_SIZE * Q_DEPTH

    var blocks_host = ctx.enqueue_create_host_buffer[fp8](block_elems)
    for i in range(block_elems):
        blocks_host[i] = _cache_pattern(i)
    var blocks_dev = ctx.enqueue_create_buffer[fp8](block_elems)
    ctx.enqueue_copy(blocks_dev, blocks_host)
    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size * pages
    )
    for i in range(batch_size * pages):
        lut_host[i] = UInt32(i)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size * pages)
    ctx.enqueue_copy(lut_dev, lut_host)
    var cl_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size)
    var ro_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size + 1)
    ro_host[0] = 0
    for b in range(batch_size):
        cl_host[b] = UInt32(cache_len)
        ro_host[b + 1] = ro_host[b] + UInt32(seq_lens[b])
    var cl_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    ctx.enqueue_copy(cl_dev, cl_host)
    var ro_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    ctx.enqueue_copy(ro_dev, ro_host)

    # `TOPK` distinct causally visible rows per token, in a scrambled order.
    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](total * TOPK)
    var len_host = ctx.enqueue_create_host_buffer[DType.int32](total)
    var log_host = ctx.enqueue_create_host_buffer[DType.bfloat16](total)
    for b in range(batch_size):
        for s in range(seq_lens[b]):
            var t = Int(ro_host[b]) + s
            log_host[t] = _ssmax_log(cache_len + s)
            var visible = cache_len + s + 1
            var m = _coprime_multiplier(visible)
            len_host[t] = Int32(TOPK)
            for i in range(TOPK):
                var pos = (i * m + 3 * t + 1) % visible
                idx_host[t * TOPK + i] = Int32(b * pages * PAGE_SIZE + pos)
    var idx_dev = ctx.enqueue_create_buffer[DType.int32](total * TOPK)
    ctx.enqueue_copy(idx_dev, idx_host)
    var len_dev = ctx.enqueue_create_buffer[DType.int32](total)
    ctx.enqueue_copy(len_dev, len_host)

    var q_n = total * heads * B_Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[bf16](q_n)
    for i in range(q_n):
        q_host[i] = _q(i)
    comptime if ssmax_mode == 1:
        for i in range(q_n):
            var head = (i // B_Q_DEPTH) % heads
            var row = i // (heads * B_Q_DEPTH)
            q_host[i] = _ssmax_scale_host(
                q_host[i], log_host[row], _ssmax_s(head), _ssmax_b(head)
            )
    var q_dev = ctx.enqueue_create_buffer[bf16](q_n)
    ctx.enqueue_copy(q_dev, q_host)
    var kv_n = total * Q_DEPTH
    var kv_host = ctx.enqueue_create_host_buffer[bf16](kv_n)
    for i in range(kv_n):
        kv_host[i] = Scalar[bf16](Float32((i % 61) - 30) * 0.03)
    var kv_dev = ctx.enqueue_create_buffer[bf16](kv_n)
    ctx.enqueue_copy(kv_dev, kv_host)
    var wuk_n = heads * LATENT * NOPE
    var wuk_host = ctx.enqueue_create_host_buffer[bf16](wuk_n)
    for i in range(wuk_n):
        wuk_host[i] = _w_uk(i)
    var wuk_dev = ctx.enqueue_create_buffer[bf16](wuk_n)
    ctx.enqueue_copy(wuk_dev, wuk_host)
    var wuv_n = heads * V_HEAD * LATENT
    var wuv_host = ctx.enqueue_create_host_buffer[bf16](wuv_n)
    for i in range(wuv_n):
        wuv_host[i] = _w_uv(i)
    var wuv_dev = ctx.enqueue_create_buffer[bf16](wuv_n)
    ctx.enqueue_copy(wuv_dev, wuv_host)
    var freqs_n = num_keys * ROPE
    var freqs_host = ctx.enqueue_create_host_buffer[DType.float32](freqs_n)
    for i in range(freqs_n):
        freqs_host[i] = Float32(0.5) if i % 2 == 0 else Float32(0.25)
    var freqs_dev = ctx.enqueue_create_buffer[DType.float32](freqs_n)
    ctx.enqueue_copy(freqs_dev, freqs_host)
    var gamma_dev = ctx.enqueue_create_buffer[bf16](LATENT)
    ctx.enqueue_memset(gamma_dev, Scalar[bf16](1.0))
    var log_dev = ctx.enqueue_create_buffer[bf16](total)
    ctx.enqueue_copy(log_dev, log_host)
    var ss_host = ctx.enqueue_create_host_buffer[bf16](heads)
    var sb_host = ctx.enqueue_create_host_buffer[bf16](heads)
    for h in range(heads):
        ss_host[h] = _ssmax_s(h)
        sb_host[h] = _ssmax_b(h)
    var ss_dev = ctx.enqueue_create_buffer[bf16](heads)
    ctx.enqueue_copy(ss_dev, ss_host)
    var sb_dev = ctx.enqueue_create_buffer[bf16](heads)
    ctx.enqueue_copy(sb_dev, sb_host)
    var out_n = total * heads * V_HEAD
    var out_dev = ctx.enqueue_create_buffer[bf16](out_n)
    ctx.enqueue_memset(out_dev, Scalar[bf16](7.0))
    var lse_dev = ctx.enqueue_create_buffer[DType.float32](total * heads)
    ctx.enqueue_memset(lse_dev, Float32(123.0))

    comptime sm_count = ctx.default_device_info.sm_count
    var scalars = compute_mla_dispatch_scalars[
        num_heads=heads, is_fp8_kv=True, half_sms=sm_count // 2
    ](batch_size, cache_len, q_max, sm_count)
    var sa_host = ctx.enqueue_create_host_buffer[DType.int64](6)
    comptime for i in range(3):
        sa_host[i] = Int64(scalars[i])
        sa_host[3 + i] = Int64(scalars[i])
    var sa_dev = ctx.enqueue_create_buffer[DType.int64](6)
    ctx.enqueue_copy(sa_dev, sa_host)
    ctx.synchronize()

    var kv_collection = PagedKVCacheCollection[
        fp8, kv_params, PAGE_SIZE, scales_origin=MutAnyOrigin
    ](
        TileTensor(
            blocks_dev,
            row_major(
                Int64(batch_size * pages),
                Idx[1],
                Int64(1),
                Idx[PAGE_SIZE],
                Idx[1],
                Idx[Q_DEPTH],
            ),
        ).as_unsafe_any_origin(),
        TileTensor(cl_dev, row_major(batch_size))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(batch_size, pages))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max),
        UInt32(cache_len),
    )
    var kv_in_tt = TileTensor(
        kv_dev.unsafe_ptr(), row_major((total, Idx[Q_DEPTH]))
    )

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[bf16, width]:
        return kv_in_tt.load[width=width](coords)

    mla_decode_branch_bf16[
        mask_str="causal",
        sparse_mla=True,
        skip_masked_tiles=True,
        fused_absorb=fused,
        kernels=SM100MLAGraph,
    ](
        TileTensor(
            out_dev.unsafe_ptr(),
            row_major((total, Idx[heads], Idx[V_HEAD])),
        ),
        TileTensor(
            q_dev.unsafe_ptr(), row_major((total, Idx[heads], Idx[B_Q_DEPTH]))
        ),
        TileTensor(ro_dev.unsafe_ptr(), row_major(batch_size + 1)),
        TileTensor(freqs_dev.unsafe_ptr(), row_major((num_keys, Idx[ROPE]))),
        TileTensor(gamma_dev.unsafe_ptr(), row_major(Idx[LATENT])),
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            wuk_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[LATENT], Idx[NOPE])),
        ),
        TileTensor(
            wuv_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[V_HEAD], Idx[LATENT])),
        ),
        TileTensor(
            rebind[MutPointer[Int64, MutAnyOrigin]](sa_dev.unsafe_ptr()),
            row_major(Idx[6]),
        ),
        kv_input_fn,
        ctx,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](idx_dev.unsafe_ptr()),
        indices_stride=TOPK,
        topk_lengths=NonNullPointer[DType.int32](
            len_dev.unsafe_ptr().as_imm().as_unsafe_any_origin()
        ),
        lse_out=NonNullPointer[DType.float32](lse_dev),
        split_len_bound=TOPK,
        ssmax_log=maybe_null_pointer[ssmax_mode == 2](log_dev.unsafe_ptr()),
        ssmax_s=maybe_null_pointer[ssmax_mode == 2](ss_dev.unsafe_ptr()),
        ssmax_b=maybe_null_pointer[ssmax_mode == 2](sb_dev.unsafe_ptr()),
    )
    ctx.enqueue_copy(blocks_host, blocks_dev)
    var out_host = ctx.enqueue_create_host_buffer[bf16](out_n)
    ctx.enqueue_copy(out_host, out_dev)
    var lse_host = ctx.enqueue_create_host_buffer[DType.float32](total * heads)
    ctx.enqueue_copy(lse_host, lse_dev)
    ctx.synchronize()

    blocks_out = List[UInt8](length=block_elems, fill=0)
    for i in range(block_elems):
        blocks_out[i] = bitcast[DType.uint8](blocks_host[i])
    out_out = List[Float32](length=out_n, fill=0)
    for i in range(out_n):
        out_out[i] = out_host[i].cast[DType.float32]()
    lse_out = List[Float32](length=total * heads, fill=0)
    for i in range(total * heads):
        lse_out[i] = lse_host[i]

    _ = blocks_dev^
    _ = lut_dev^
    _ = cl_dev^
    _ = ro_dev^
    _ = idx_dev^
    _ = len_dev^
    _ = q_dev^
    _ = kv_dev^
    _ = wuk_dev^
    _ = wuv_dev^
    _ = freqs_dev^
    _ = gamma_dev^
    _ = out_dev^
    _ = lse_dev^
    _ = sa_dev^
    _ = log_dev^
    _ = ss_dev^
    _ = sb_dev^


def run_case[
    heads: Int
](
    ctx: DeviceContext, name: StaticString, seq_lens: List[Int], cache_len: Int
) raises:
    print(t"absorb_q {name}: heads={heads} cache_len={cache_len}")
    var blocks_ref = List[UInt8]()
    var out_ref = List[Float32]()
    var lse_ref = List[Float32]()
    _run_branch[heads, False](
        ctx, seq_lens, cache_len, blocks_ref, out_ref, lse_ref
    )
    var blocks = List[UInt8]()
    var out = List[Float32]()
    var lse = List[Float32]()
    _run_branch[heads, True](ctx, seq_lens, cache_len, blocks, out, lse)

    var max_abs = Float32(0)
    for v in out_ref:
        assert_true(not isnan(v) and not isinf(v), "reference not finite")
        max_abs = max(max_abs, abs(v))
    assert_true(max_abs > 0, "the reference output is all zero")

    for i in range(len(blocks)):
        assert_equal(blocks[i], blocks_ref[i], "the cache bytes differ")
    var out_diff = 0
    var max_out_err = Float32(0)
    for i in range(len(out)):
        assert_true(not isnan(out[i]) and not isinf(out[i]), "output NaN")
        if out[i] != out_ref[i]:
            out_diff += 1
            max_out_err = max(max_out_err, abs(out[i] - out_ref[i]))
        assert_almost_equal(out[i], out_ref[i], atol=2e-2, rtol=2e-2)
    var lse_diff = 0
    var max_lse_err = Float32(0)
    for i in range(len(lse)):
        if lse[i] != lse_ref[i]:
            lse_diff += 1
            max_lse_err = max(max_lse_err, abs(lse[i] - lse_ref[i]))
        assert_almost_equal(lse[i], lse_ref[i], atol=5e-3, rtol=5e-3)
    print(
        t"  max_out={max_abs} out_diff={out_diff}/{len(out)}"
        t" max_out_err={max_out_err} lse_diff={lse_diff}/{len(lse)}"
        t" max_lse_err={max_lse_err}"
    )


def run_ssmax_case[
    heads: Int
](
    ctx: DeviceContext, name: StaticString, seq_lens: List[Int], cache_len: Int
) raises:
    """The folded SSMax equals a host-scaled query bit for bit."""
    print(t"ssmax fold {name}: heads={heads} cache_len={cache_len}")
    var blocks_ref = List[UInt8]()
    var out_ref = List[Float32]()
    var lse_ref = List[Float32]()
    _run_branch[heads, True, 1](
        ctx, seq_lens, cache_len, blocks_ref, out_ref, lse_ref
    )
    var blocks = List[UInt8]()
    var out = List[Float32]()
    var lse = List[Float32]()
    _run_branch[heads, True, 2](ctx, seq_lens, cache_len, blocks, out, lse)
    var blocks_raw = List[UInt8]()
    var out_raw = List[Float32]()
    var lse_raw = List[Float32]()
    _run_branch[heads, True, 0](
        ctx, seq_lens, cache_len, blocks_raw, out_raw, lse_raw
    )

    var block_diffs = 0
    for i in range(len(blocks)):
        if blocks[i] != blocks_ref[i]:
            block_diffs += 1
    var out_diffs = 0
    for i in range(len(out)):
        if out[i] != out_ref[i]:
            out_diffs += 1
    var lse_diffs = 0
    for i in range(len(lse)):
        if lse[i] != lse_ref[i]:
            lse_diffs += 1
    print(
        t"  diffs: cache bytes {block_diffs}/{len(blocks)} out"
        t" {out_diffs}/{len(out)} lse {lse_diffs}/{len(lse)}"
    )
    assert_equal(block_diffs, 0, "the cache bytes differ")
    assert_equal(out_diffs, 0, "the folded output differs")
    assert_equal(lse_diffs, 0, "the folded LSE differs")
    # The scale must matter, or the comparison above proves nothing.
    var moved = 0
    for i in range(len(out)):
        if out[i] != out_raw[i]:
            moved += 1
    assert_true(moved > len(out) // 2, "SSMax left the output unchanged")
    print(t"  folded == host-scaled; scale moved {moved}/{len(out)} outputs")


def run_scale_case[heads: Int](ctx: DeviceContext, rows: Int) raises:
    """`_ssmax_scale_q`, the route past the fold, equals the host chain."""
    print(t"ssmax scale pass: heads={heads} rows={rows}")
    comptime bf16 = DType.bfloat16
    var n = rows * heads * B_Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[bf16](n)
    for i in range(n):
        q_host[i] = _q(i)
    var q_dev = ctx.enqueue_create_buffer[bf16](n)
    ctx.enqueue_copy(q_dev, q_host)
    var log_host = ctx.enqueue_create_host_buffer[bf16](rows)
    for r in range(rows):
        log_host[r] = _ssmax_log(37 * r + 5)
    var log_dev = ctx.enqueue_create_buffer[bf16](rows)
    ctx.enqueue_copy(log_dev, log_host)
    var ss_host = ctx.enqueue_create_host_buffer[bf16](heads)
    var sb_host = ctx.enqueue_create_host_buffer[bf16](heads)
    for h in range(heads):
        ss_host[h] = _ssmax_s(h)
        sb_host[h] = _ssmax_b(h)
    var ss_dev = ctx.enqueue_create_buffer[bf16](heads)
    ctx.enqueue_copy(ss_dev, ss_host)
    var sb_dev = ctx.enqueue_create_buffer[bf16](heads)
    ctx.enqueue_copy(sb_dev, sb_host)
    var scaled = _ssmax_scale_q[heads, B_Q_DEPTH](
        TileTensor(
            q_dev.unsafe_ptr(), row_major((rows, Idx[heads], Idx[B_Q_DEPTH]))
        ),
        maybe_null_pointer[True](log_dev.unsafe_ptr()),
        maybe_null_pointer[True](ss_dev.unsafe_ptr()),
        maybe_null_pointer[True](sb_dev.unsafe_ptr()),
        ctx,
    )
    var out_host = ctx.enqueue_create_host_buffer[bf16](n)
    ctx.enqueue_copy(out_host, scaled)
    ctx.synchronize()
    for i in range(n):
        var head = (i // B_Q_DEPTH) % heads
        var row = i // (heads * B_Q_DEPTH)
        var want = _ssmax_scale_host(
            q_host[i], log_host[row], _ssmax_s(head), _ssmax_b(head)
        )
        assert_equal(out_host[i], want, "the scale pass differs from the host")
    _ = q_dev^
    _ = log_dev^
    _ = ss_dev^
    _ = sb_dev^
    _ = scaled^


def main() raises:
    with DeviceContext() as ctx:
        comptime if ctx.target.is_nvidia_gpu() and _is_sm10x_gpu(
            ctx.default_device_info
        ):
            run_case[8](ctx, "decode_b4", [1, 1, 1, 1], cache_len=300)
            run_case[8](
                ctx, "verify_b8x4", [4, 4, 4, 4, 4, 4, 4, 4], cache_len=300
            )
            run_case[8](
                ctx,
                "verify_b16x4",
                [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
                cache_len=300,
            )
            run_case[8](ctx, "ragged", [1, 3, 2], cache_len=301)
            run_case[8](ctx, "long_row", [1, 40, 4], cache_len=250)
            run_case[16](ctx, "h16", [4, 4, 4], cache_len=300)
            run_case[64](ctx, "h64", [1, 3, 2], cache_len=300)
            run_scale_case[8](ctx, 5)
            run_scale_case[8](ctx, 64)
            run_scale_case[16](ctx, 33)
            run_ssmax_case[8](ctx, "decode_b4", [1, 1, 1, 1], cache_len=300)
            run_ssmax_case[8](
                ctx, "verify_b8x4", [4, 4, 4, 4, 4, 4, 4, 4], cache_len=300
            )
            run_ssmax_case[8](ctx, "ragged", [1, 3, 2], cache_len=301)
            run_ssmax_case[8](ctx, "long_row", [1, 40, 4], cache_len=250)
            run_ssmax_case[16](ctx, "h16", [4, 4, 4], cache_len=300)
            run_ssmax_case[64](ctx, "h64", [1, 3, 2], cache_len=300)
