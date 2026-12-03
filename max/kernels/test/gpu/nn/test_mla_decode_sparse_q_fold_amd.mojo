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

"""Byte-compares the folded sparse FP8 Q cast with the two-pass chain.

`mla_decode_branch_bf16` folds the sparse ARM FP8 Q cast into the two kernels
that produce Q. The fused RoPE/RMSNorm prologue writes its rotated columns
straight into the FP8 Q buffer through `out_rope_dtype`, and the `q_nope @
w_uk` projection writes its latent columns through `_mla_q_nope_fp8_w_uk`'s
epilogue. The fold replaces a two-pass chain -- fill a BF16 staging buffer
from the same two producers, then cast whole rows with
`convert_bf16_to_fp8_e4m3fn` -- so its contract is byte equality, not a
tolerance. Both chains run from identical inputs at K3.1's served sparse
decode geometry; Q is poisoned to zeros before the folded chain so a
producer that skipped its columns fails, and a deliberately rescaled rotary
table must fail the compare, so a comparison that cannot fail cannot pass.
"""

from std.collections import List
from std.math import ceildiv, cos, sin
from std.testing import assert_true

from internal_utils.fp8_utils import cast_saturating
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, TileTensor, row_major
from layout.layout import Layout
from linalg.bmm import _batched_matmul_gpu
from max.gpu.host import DeviceBuffer, DeviceContext, default_accelerator
from nn.attention.gpu.mla_graph import (
    _mla_q_nope_fp8_w_uk,
    convert_bf16_to_fp8_e4m3fn,
    mla_fused_rope_rmsnorm_quantization,
)

# K3.1 at TP8 x DCP8: 96 query heads over 8 ranks, a 512-wide latent plus the
# 64-wide rotary tail the published cache row carries.
comptime NUM_HEADS = 12
comptime KV_LATENT_DIM = 512
comptime ROPE_DIM = 64
comptime K_CACHE_DIM = KV_LATENT_DIM + ROPE_DIM
comptime QK_NOPE_HEAD_DIM = 128
comptime Q_HEAD_DIM = QK_NOPE_HEAD_DIM + ROPE_DIM
comptime PAGE_SIZE = 128
comptime TOPK = 2048
comptime SCALE = Float32(0.0625)
comptime EPSILON = Float32(1e-6)

comptime KV_PARAMS = KVCacheStaticParams(
    num_heads=1, head_size=K_CACHE_DIM, is_mla=True
)

comptime FoldCache[dtype: DType] = PagedKVCacheCollection[
    dtype,
    KV_PARAMS,
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
]


def _value(seed: Int) -> Float32:
    """Deterministic pseudo-random value in [-1, 1)."""
    var x = UInt32(seed) * UInt32(1664525) + UInt32(1013904223)
    x = x ^ (x >> UInt32(13))
    x = x * UInt32(1274126177)
    x = x ^ (x >> UInt32(16))
    return Float32(Int(x & UInt32(0xFFFF))) * (2.0 / 65536.0) - 1.0


def _freqs(num_keys: Int, factor: Float64) -> List[Float32]:
    """An interleaved (cos, sin) table, `factor` scaling every coefficient.

    A real table rather than the identity one the no-RoPE shapes use: the fold
    only moves where the FP32 rotation is rounded, so the values have to land
    off the BF16 grid for the two roundings to be told apart at all.
    """
    var table = List[Float32](length=num_keys * ROPE_DIM, fill=Float32(0))
    for r in range(num_keys):
        for d in range(ROPE_DIM // 2):
            var theta = Float64(r) * 0.013 + Float64(d) * 0.017
            table[r * ROPE_DIM + 2 * d] = Float32(cos(theta) * factor)
            table[r * ROPE_DIM + 2 * d + 1] = Float32(sin(theta) * factor)
    return table^


def _bit_diffs[
    dt: DType
](got: List[Scalar[dt]], want: List[Scalar[dt]], count: Int) -> Tuple[Int, Int]:
    """Returns the count of differing elements and the first differing index."""
    var bad = 0
    var first = -1
    for i in range(count):
        if got[i].to_bits() != want[i].to_bits():
            bad += 1
            if first < 0:
                first = i
    return (bad, first)


def _run_fold_case[
    dcp_size: Int,
](
    name: String,
    ctx: DeviceContext,
    dcp_rank: Int,
    seq_lens: List[Int],
    topk_lengths: List[Int],
    cache_len: Int,
) raises:
    """Runs both Q chains at one batch shape and byte-compares them.

    Parameters:
        dcp_size: Ranks of the decode context-parallel group sharing each
            request's KV positions.

    Args:
        name: Label for the printed summary.
        ctx: The device context.
        dcp_rank: This rank's index in that group.
        seq_lens: Query tokens per request (ragged allowed).
        topk_lengths: Slots of each row's selection to read.
        cache_len: Cached positions per request.
    """
    comptime fp8 = DType.float8_e4m3fn
    comptime bf16 = DType.bfloat16
    comptime q_row_elems = NUM_HEADS * Q_HEAD_DIM
    comptime fold_row_elems = NUM_HEADS * K_CACHE_DIM
    var entries = len(seq_lens)
    var rows = 0
    var q_max = 0
    for b in range(entries):
        rows += seq_lens[b]
        q_max = max(q_max, seq_lens[b])
    if len(topk_lengths) != rows:
        raise Error("one top-k count per query row")
    var q_elems = rows * fold_row_elems

    # One identity-paged pool per request: entry `b`'s row `r` is page
    # `b * pages + r // PAGE_SIZE`, slot `r % PAGE_SIZE`.
    var pages = ceildiv(cache_len + q_max + 1, PAGE_SIZE)
    var num_pages = entries * pages
    var num_rows = num_pages * PAGE_SIZE
    var pool = List[Scalar[fp8]](
        length=num_rows * K_CACHE_DIM, fill=Scalar[fp8](0)
    )
    for i in range(num_rows * K_CACHE_DIM):
        pool[i] = cast_saturating[fp8](_value(101 + i) * 8.0)
    var blocks = ctx.enqueue_create_buffer[fp8](num_rows * K_CACHE_DIM)
    ctx.enqueue_copy(blocks, pool)

    var lut_host = List[UInt32](length=num_pages, fill=UInt32(0))
    for b in range(entries):
        for p in range(pages):
            lut_host[b * pages + p] = UInt32(b * pages + p)
    var lut = ctx.enqueue_create_buffer[.uint32](num_pages)
    ctx.enqueue_copy(lut, lut_host)
    var cache_lengths = ctx.enqueue_create_buffer[.uint32](entries)
    cache_lengths.enqueue_fill(UInt32(cache_len))

    var kv_collection = FoldCache[fp8](
        rebind[FoldCache[fp8].blocks_tt_type](
            TileTensor(
                blocks,
                row_major(
                    Int64(num_pages),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[K_CACHE_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths, row_major(Int64(entries)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut, row_major(Int64(entries), Int64(pages)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max),
        UInt32(cache_len),
    )

    # QK RoPE input: `[rows, heads, 128 nope + 64 rope]` BF16.
    var q_host = List[Scalar[bf16]](
        length=rows * q_row_elems, fill=Scalar[bf16](0)
    )
    for i in range(rows * q_row_elems):
        q_host[i] = Scalar[bf16](_value(1 + i))
    var q_buf = ctx.enqueue_create_buffer[bf16](rows * q_row_elems)
    ctx.enqueue_copy(q_buf, q_host)
    var q_tt = TileTensor(
        q_buf, row_major(rows, Idx[NUM_HEADS], Idx[Q_HEAD_DIM])
    )
    var q_rope = q_tt[:, :, Idx[QK_NOPE_HEAD_DIM] :].reshape(
        Layout(
            (rows, Idx[NUM_HEADS], Idx[ROPE_DIM]),
            (Idx[q_row_elems], Idx[Q_HEAD_DIM], Idx[1]),
        )
    )
    var q_nope_t = q_tt.reshape(
        Layout(
            (Idx[NUM_HEADS], rows, Idx[QK_NOPE_HEAD_DIM]),
            (Idx[Q_HEAD_DIM], Idx[q_row_elems], Idx[1]),
        )
    )

    comptime w_elems = NUM_HEADS * KV_LATENT_DIM * QK_NOPE_HEAD_DIM
    var w_host = List[Scalar[bf16]](length=w_elems, fill=Scalar[bf16](0))
    for i in range(w_elems):
        w_host[i] = Scalar[bf16](_value(7 + i) * 0.25)
    var w_buf = ctx.enqueue_create_buffer[bf16](w_elems)
    ctx.enqueue_copy(w_buf, w_host)
    var w_uk = TileTensor(
        w_buf,
        row_major((Idx[NUM_HEADS], Idx[KV_LATENT_DIM], Idx[QK_NOPE_HEAD_DIM])),
    )

    var gamma_host = List[Scalar[bf16]](
        length=KV_LATENT_DIM, fill=Scalar[bf16](1)
    )
    var gamma = ctx.enqueue_create_buffer[bf16](KV_LATENT_DIM)
    ctx.enqueue_copy(gamma, gamma_host)

    var kv_in_host = List[Scalar[bf16]](
        length=rows * K_CACHE_DIM, fill=Scalar[bf16](0)
    )
    for i in range(rows * K_CACHE_DIM):
        kv_in_host[i] = Scalar[bf16](_value(3 + i) * 0.5)
    var kv_in = ctx.enqueue_create_buffer[bf16](rows * K_CACHE_DIM)
    ctx.enqueue_copy(kv_in, kv_in_host)

    var num_keys = cache_len + q_max + 1
    var freqs_host = _freqs(num_keys, 1.0)
    var freqs = ctx.enqueue_create_buffer[.float32](num_keys * ROPE_DIM)
    ctx.enqueue_copy(freqs, freqs_host)

    var row_offsets_host = List[UInt32](length=entries + 1, fill=UInt32(0))
    var offset = 0
    for b in range(entries):
        offset += seq_lens[b]
        row_offsets_host[b + 1] = UInt32(offset)
    var row_offsets = ctx.enqueue_create_buffer[.uint32](entries + 1)
    ctx.enqueue_copy(row_offsets, row_offsets_host)

    var freqs_tt = TileTensor(freqs, row_major(num_keys, Idx[ROPE_DIM]))
    var gamma_tt = TileTensor(gamma, row_major(Idx[KV_LATENT_DIM]))
    var row_offsets_tt = TileTensor(row_offsets, row_major(entries + 1))
    var kv_in_tt = TileTensor(kv_in, row_major(rows, Idx[K_CACHE_DIM]))

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[bf16, width]:
        return kv_in_tt.load[width=width](coords)

    # The BF16 staging both chains share. Its latent view only lends the
    # folded projection its output shape and strides; the two-pass chain is
    # the one that writes it.
    var staging_buf = ctx.enqueue_create_buffer[bf16](q_elems)
    var staging = TileTensor(
        staging_buf,
        row_major(rows, Idx[NUM_HEADS], Idx[K_CACHE_DIM]),
    )
    var staging_rope = staging[:, :, Idx[KV_LATENT_DIM] :].reshape(
        Layout(
            (rows, Idx[NUM_HEADS], Idx[ROPE_DIM]),
            (Idx[fold_row_elems], Idx[K_CACHE_DIM], Idx[1]),
        )
    )
    var staging_nope = staging.reshape(
        Layout(
            (Idx[NUM_HEADS], rows, Idx[KV_LATENT_DIM]),
            (Idx[K_CACHE_DIM], Idx[fold_row_elems], Idx[1]),
        )
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_prologue[
        out_dtype: DType
    ](
        out_rope: TileTensor[mut=True, out_dtype, ...],
        freqs_cis: TileTensor[.float32, ...],
    ) raises {var, imm kv_input_fn}:
        mla_fused_rope_rmsnorm_quantization[
            dcp_size=dcp_size, dcp_interleave=1
        ](
            out_rope,
            q_rope,
            row_offsets_tt,
            freqs_cis,
            gamma_tt,
            kv_collection,
            UInt32(0),
            EPSILON,
            kv_input_fn,
            ctx,
            dcp_rank,
        )

    # Chain 1, folded: each producer stores its columns straight into FP8.
    var q_fold_buf = ctx.enqueue_create_buffer[fp8](q_elems)
    ctx.enqueue_memset(q_fold_buf, 0)
    var q_fold = TileTensor(
        q_fold_buf, row_major(rows, Idx[NUM_HEADS], Idx[K_CACHE_DIM])
    )
    var q_fold_rope = q_fold[:, :, Idx[KV_LATENT_DIM] :].reshape(
        Layout(
            (rows, Idx[NUM_HEADS], Idx[ROPE_DIM]),
            (Idx[fold_row_elems], Idx[K_CACHE_DIM], Idx[1]),
        )
    )
    run_prologue(q_fold_rope, freqs_tt)
    _mla_q_nope_fp8_w_uk[NUM_HEADS, KV_LATENT_DIM, K_CACHE_DIM](
        staging_nope,
        q_nope_t,
        w_uk,
        q_fold_buf.unsafe_ptr(),
        rows,
        ctx,
    )
    ctx.synchronize()

    # Chain 2, two-pass: the same producers into BF16 staging, then one cast
    # pass over every row.
    run_prologue(staging_rope, freqs_tt)
    _batched_matmul_gpu[transpose_b=True](staging_nope, q_nope_t, w_uk, ctx)
    var q_ref_buf = ctx.enqueue_create_buffer[fp8](q_elems)
    var q_ref = TileTensor(
        q_ref_buf,
        row_major(rows, Idx[NUM_HEADS], Idx[K_CACHE_DIM]),
    )
    convert_bf16_to_fp8_e4m3fn(staging, q_ref, ctx)
    ctx.synchronize()

    var q_fold_host = List[Scalar[fp8]](length=q_elems, fill=Scalar[fp8](0))
    var q_ref_host = List[Scalar[fp8]](length=q_elems, fill=Scalar[fp8](0))
    ctx.enqueue_copy(q_fold_host, q_fold_buf)
    ctx.enqueue_copy(q_ref_host, q_ref_buf)
    ctx.synchronize()

    var nonzero = 0
    var zero_bits = Scalar[fp8](0).to_bits()
    for i in range(q_elems):
        if q_ref_host[i].to_bits() != zero_bits:
            nonzero += 1
    assert_true(
        nonzero * 2 > q_elems,
        (
            "the reference Q is mostly zero: the compared rows are not the ones"
            " the producers filled"
        ),
    )

    var q_diffs, q_first = _bit_diffs(q_fold_host, q_ref_host, q_elems)
    assert_true(
        q_first < 0,
        String(
            t"{name}: the folded FP8 Q differs from the two-pass cast at "
            t"row {q_first // fold_row_elems}, "
            t"head {(q_first % fold_row_elems) // K_CACHE_DIM}, "
            t"col {q_first % K_CACHE_DIM} "
            t"({q_diffs}/{q_elems} elements)"
        ),
    )

    # The same rotary table scaled by 1.5, through the two-pass chain: the Q
    # byte compare has to see it, or it could not have passed above.
    var freqs_bad = ctx.enqueue_create_buffer[.float32](num_keys * ROPE_DIM)
    ctx.enqueue_copy(freqs_bad, _freqs(num_keys, 1.5))
    var q_bad_buf = ctx.enqueue_create_buffer[fp8](q_elems)
    run_prologue(
        staging_rope, TileTensor(freqs_bad, row_major(num_keys, Idx[ROPE_DIM]))
    )
    _batched_matmul_gpu[transpose_b=True](staging_nope, q_nope_t, w_uk, ctx)
    convert_bf16_to_fp8_e4m3fn(
        staging,
        TileTensor(
            q_bad_buf,
            row_major(rows, Idx[NUM_HEADS], Idx[K_CACHE_DIM]),
        ),
        ctx,
    )
    ctx.synchronize()
    var q_bad_host = List[Scalar[fp8]](length=q_elems, fill=Scalar[fp8](0))
    ctx.enqueue_copy(q_bad_host, q_bad_buf)
    ctx.synchronize()
    var q_bad_diffs, _ = _bit_diffs(q_bad_host, q_ref_host, q_elems)
    assert_true(
        q_bad_diffs > 0, "a rescaled rotary table left the Q bytes unchanged"
    )

    print(
        t"{name}: rows={rows} entries={entries} cache_len={cache_len}"
        t" dcp={dcp_size}/{dcp_rank} q_bytes={q_elems}"
        t" q_diffs={q_diffs} q_bad_diffs={q_bad_diffs}"
    )

    _ = q_buf^
    _ = w_buf^
    _ = gamma^
    _ = kv_in^
    _ = freqs^
    _ = freqs_bad^
    _ = row_offsets^
    _ = staging_buf^
    _ = q_fold_buf^
    _ = q_ref_buf^
    _ = q_bad_buf^
    _ = blocks^
    _ = cache_lengths^
    _ = lut^
    _ = kv_collection^


def main() raises:
    comptime if default_accelerator().is_amd_gpu():
        with DeviceContext() as ctx:
            # K3.1's served decode: one token per request, a full selection,
            # stored by rank 0 of a DCP8 group.
            _run_fold_case[8](
                "k31_fold_b4_full_topk",
                ctx,
                0,
                [1, 1, 1, 1],
                [TOPK, TOPK, TOPK, TOPK],
                8191,
            )
            # The narrowest partial row that still ranks more than one key,
            # and a single rank that stores every position.
            _run_fold_case[1]("k31_fold_b1_three_slots", ctx, 0, [1], [3], 513)
            print("test_mla_decode_sparse_q_fold_amd: ALL PASSED")
