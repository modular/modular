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
"""Host-side test data and oracle shared by the MSA kernel tests, and the
MSA indexer tests' inputs, cache layouts, and score model.

The f64 oracle (`msa_ref_f64`) follows the semantics of the SM100 suite's
`_blocksparse_oracle`: each query token of kv head `h` attends the keys of
the blocks its `q2k` row selects — batch-local ids, bottom-right causal, with
`-1` and ids past the batch's last block dropped, a repeat attended once —
and `O = 0` for a token that sees no key. The selection builder
(`fill_selection`) emits shuffled rows (score order, not block order) that
always hold the token's diagonal block, as the indexer's `local_blocks = 1`
produces; dirty rows add `-1` padding, out-of-range ids, and occasionally a
past-diagonal-only row. `quantize_mxint8` builds the MXINT8 cache pairs
(lattice scales dequantize exactly in fp16, absmax scales as the cache writer
quantizes).

The indexer side (`Inputs`, `Case`) builds the MSA indexer's inputs and its
index-K cache layouts, and models its scores (the dot rounded once to fp16,
then fp32 as on the device) with its top-k (ties to the smaller block).
"""

from std.math import ceildiv, exp, max, min, sqrt
from std.memory import bitcast
from std.utils.numerics import nan

from max.gpu.host import DeviceBuffer, DeviceContext
from builtin_kernels.qaic.attention.msa_indexer_ops import (
    KDT_BF16,
    KDT_F16,
    KDT_NVFP4,
    UPtr,
    msa_esz,
    msa_k_scaled,
)

from builtin_kernels.qaic.rope_split_store import mxint8_block

comptime D: Int = 128
comptime BLK: Int = 128
comptime MXB: Int = mxint8_block[D]()
comptime SB: Int = D // MXB

comptime KV_FP16: Int = 0
# MXINT8 with exact lattice scales: bit-identical to fp16 on the dequantized
# cache.
comptime KV_MXINT8_LATTICE: Int = 1
# MXINT8 with absmax scales, as the cache writer quantizes.
comptime KV_MXINT8_ABSMAX: Int = 2


struct Rng(Copyable, Movable):
    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_sym(mut self) -> Float32:
        """Uniform in [-1, 1)."""
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(32768.0) - 1

    def below(mut self, n: Int) -> Int:
        return Int(self.next_u32()) % n


@fieldwise_init
struct Seq(Copyable, ImplicitlyCopyable, Movable):
    var q_len: Int
    var cache_len: Int


def fill_selection(
    mut rng: Rng,
    row: MutPointer[Int32, _],
    topk: Int,
    qpos: Int,
    num_blocks: Int,
    dirty: Bool,
):
    """Writes one token's selection row: distinct ids, score order.

    The row always holds the token's diagonal block, as the indexer's
    `local_blocks = 1` produces. A dirty row adds `-1` padding, out-of-range
    ids, and with probability 1/13 past-diagonal-only content, so the token
    sees no key.
    """
    var diag = qpos // BLK
    var pool = List[Int32]()
    for i in range(num_blocks):
        if i != diag:
            pool.append(Int32(i))
    for i in range(len(pool) - 1, 0, -1):
        var j = rng.below(i + 1)
        var t = pool[i]
        pool[i] = pool[j]
        pool[j] = t
    var picks = List[Int32]()
    picks.append(Int32(diag))
    for i in range(min(topk - 1, len(pool))):
        picks.append(pool[i])
    while len(picks) < topk:
        picks.append(Int32(-1))
    for i in range(len(picks) - 1, 0, -1):
        var j = rng.below(i + 1)
        var t = picks[i]
        picks[i] = picks[j]
        picks[j] = t
    for i in range(topk):
        row.unsafe_offset(i)[] = picks[i]
    if not dirty:
        return
    if rng.below(13) == 0 and diag + 1 < num_blocks:
        # Only a block past the diagonal: the token sees no key.
        for i in range(topk):
            row.unsafe_offset(i)[] = Int32(-1)
        row.unsafe_offset(rng.below(topk))[] = Int32(diag + 1)
        return
    for i in range(topk):
        if row.unsafe_offset(i)[] == Int32(diag):
            continue
        var u = rng.below(8)
        if u == 0:
            row.unsafe_offset(i)[] = Int32(-1)
        elif u == 1:
            row.unsafe_offset(i)[] = Int32(num_blocks + rng.below(4))


def lattice_scale(flat_index: Int) -> Float32:
    """Returns `m * 2^-e`, `m` odd in 1..15 and `e` in 7..10, hashed off the
    scale's flat index: a code of at most 7 bits times it fits fp16's 11-bit
    significand, so the dequant is exact."""
    var h = (flat_index * 2654435761) & 0x7FFFFFF
    var v = Float32(2 * (h % 8) + 1)
    for _ in range(7 + (h // 8) % 4):
        v = v * Float32(0.5)
    return v


def _round_code(x: Float32) -> Int:
    var c = Int(x + 0.5) if x >= 0 else -Int(-x + 0.5)
    return max(-127, min(127, c))


def quantize_mxint8(
    kv: MutPointer[Float16, _],
    codes: MutPointer[Int8, _],
    scales: MutPointer[Float16, _],
    n_rows: Int,
    n_kv_heads: Int,
    lattice: Bool,
):
    """Quantizes each `MXB`-wide block of `kv`'s `n_rows` cache rows and
    overwrites `kv` with the dequantized values. A NaN row (past a
    sequence's end) gets NaN scales and arbitrary codes."""
    for blk in range(n_rows * n_kv_heads * SB):
        var e0 = blk * MXB
        var amax = Float32(0)
        var nan_row = False
        for d in range(MXB):
            var x = kv.unsafe_offset(e0 + d)[].cast[.float32]()
            if x != x:
                nan_row = True
            else:
                amax = max(amax, abs(x))
        if nan_row:
            scales.unsafe_offset(blk)[] = nan[DType.float16]()
            for d in range(MXB):
                codes.unsafe_offset(e0 + d)[] = Int8(Int(d % 251) - 125)
            continue
        var s: Float32
        if lattice:
            s = lattice_scale(blk)
        else:
            s = Float16(max(amax, Float32(1.0e-3)) / 127).cast[.float32]()
        scales.unsafe_offset(blk)[] = Float16(s)
        for d in range(MXB):
            var c = _round_code(kv.unsafe_offset(e0 + d)[].cast[.float32]() / s)
            codes.unsafe_offset(e0 + d)[] = Int8(c)
            kv.unsafe_offset(e0 + d)[] = Float16(Float32(c) * s)


def msa_ref_f64(
    q: ImmPointer[Float16, _],
    kv: ImmPointer[Float16, _],
    o_ref: MutPointer[Float32, _],
    lut: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    seqs: List[Seq],
    group: Int,
    n_kv_heads: Int,
    topk: Int,
    total_q: Int,
    max_pages_per_seq: Int,
    scale: Float64,
    head_dim: Int = D,
):
    """Computes the reference output in f64, per the module docstring's
    semantics."""
    var H = group * n_kv_heads
    var row_stride = n_kv_heads * head_dim
    var page_elems = 2 * BLK * row_stride
    var q0 = 0
    for b in range(len(seqs)):
        var seqlen_k = seqs[b].cache_len + seqs[b].q_len
        var num_blocks = ceildiv(seqlen_k, BLK)
        for i in range(seqs[b].q_len):
            var tok = q0 + i
            var qpos = seqs[b].cache_len + i
            for kh in range(n_kv_heads):
                var keys = List[Int]()
                var seen = List[Bool](length=num_blocks, fill=False)
                for s in range(topk):
                    var blk = Int(
                        q2k.unsafe_offset((kh * total_q + tok) * topk + s)[]
                    )
                    if blk < 0 or blk >= num_blocks or seen[blk]:
                        continue
                    seen[blk] = True
                    for c in range(BLK):
                        var kp = blk * BLK + c
                        if kp < seqlen_k and kp <= qpos:
                            keys.append(kp)
                var k_offs = List[Int](capacity=len(keys))
                for kp in keys:
                    var page = Int(
                        lut.unsafe_offset(b * max_pages_per_seq + kp // BLK)[]
                    )
                    k_offs.append(
                        page * page_elems
                        + (kp % BLK) * row_stride
                        + kh * head_dim
                    )
                for g in range(group):
                    var hh = kh * group + g
                    var q_base = (tok * H + hh) * head_dim
                    if len(keys) == 0:
                        for d in range(head_dim):
                            o_ref.unsafe_offset(q_base + d)[] = 0
                        continue
                    var logits = List[Float64](length=len(keys), fill=0)
                    var mx = Float64(-1.0e300)
                    for k in range(len(keys)):
                        var k_off = k_offs[k]
                        var acc = Float64(0)
                        for d in range(head_dim):
                            acc += Float64(
                                q.unsafe_offset(q_base + d)[].cast[.float32]()
                            ) * Float64(
                                kv.unsafe_offset(k_off + d)[].cast[.float32]()
                            )
                        logits[k] = acc * scale
                        mx = max(mx, logits[k])
                    var l = Float64(0)
                    for k in range(len(keys)):
                        logits[k] = exp(logits[k] - mx)
                        l += logits[k]
                    for d in range(head_dim):
                        var acc = Float64(0)
                        for k in range(len(keys)):
                            var v_off = k_offs[k] + BLK * row_stride
                            acc += logits[k] * Float64(
                                kv.unsafe_offset(v_off + d)[].cast[.float32]()
                            )
                        o_ref.unsafe_offset(q_base + d)[] = Float32(acc / l)
        q0 += seqs[b].q_len


@fieldwise_init
struct MsaCheck(Copyable, Movable):
    """`MsaCase.check`'s comparison of the launches against the reference."""

    var err: Float32
    var ref_max: Float32
    var finite: Bool
    # Both pipelined launches and the serialized one agree bitwise.
    var det_ok: Bool
    var worst: Int
    # Elements where the unsplit launch differs bitwise from the first.
    var n_vs_unsplit: Int

    def passed(self) -> Bool:
        # The dense MLA decode suite's tolerance: absolute, plus relative so
        # a near-zero output cannot pass.
        return (
            self.finite
            and self.err <= Float32(1.0e-2)
            and self.err <= Float32(0.1) * self.ref_max
            and self.det_ok
        )


struct MsaCase(Movable):
    """One MSA launch case: host data, its f64 reference, and device buffers.

    The paged cache is laid out in reverse page order with the rows past
    each sequence's end poisoned with NaN, so a read past the end fails.
    Edit selection rows through `sel_row`, then `upload`; launch into
    `out_ptr(i)`, then `download` and `check`. Outputs 0 and 1 are two
    pipelined launches, 2 the serialized one, 3 an optional unsplit
    reference. Every output starts as NaN, so a row the kernel never writes
    fails, including the rows of tokens that see no key and must read 0.
    """

    comptime N_OUT = 4

    var seqs: List[Seq]
    var group: Int
    var n_kv_heads: Int
    var topk: Int
    var batch: Int
    var total_q: Int
    var max_pages_per_seq: Int
    var q_elems: Int
    var kv_elems: Int
    var sel_elems: Int
    # Logits of order one at this scale, so the softmax is not flat.
    var scale: Float64
    var q_host: List[Float16]
    var kv_host: List[Float16]
    var o_ref: List[Float32]
    var qoff_host: List[UInt32]
    var clen_host: List[UInt32]
    var lut_host: List[UInt32]
    var sel_host: List[Int32]
    var o_host: List[List[Float16]]
    var q_dev: DeviceBuffer[DType.float16]
    var kv_dev: DeviceBuffer[DType.float16]
    var qoff_dev: DeviceBuffer[DType.uint32]
    var clen_dev: DeviceBuffer[DType.uint32]
    var lut_dev: DeviceBuffer[DType.uint32]
    var sel_dev: DeviceBuffer[DType.int32]
    var o_dev: List[DeviceBuffer[DType.float16]]

    def __init__(
        out self,
        ctx: DeviceContext,
        seqs: List[Seq],
        group: Int,
        n_kv_heads: Int,
        topk: Int,
        dirty: Bool,
        seed: UInt32,
    ) raises:
        self.seqs = seqs.copy()
        self.group = group
        self.n_kv_heads = n_kv_heads
        self.topk = topk
        self.batch = len(seqs)
        self.total_q = 0
        self.max_pages_per_seq = 0
        var total_pages = 0
        for b in range(self.batch):
            self.total_q += seqs[b].q_len
            var pages_b = (seqs[b].cache_len + seqs[b].q_len + BLK - 1) // BLK
            total_pages += pages_b
            self.max_pages_per_seq = max(self.max_pages_per_seq, pages_b)
        var H = group * n_kv_heads
        var page_elems = 2 * BLK * n_kv_heads * D
        var lut_elems = self.batch * self.max_pages_per_seq
        self.q_elems = self.total_q * H * D
        self.kv_elems = total_pages * page_elems
        self.sel_elems = n_kv_heads * self.total_q * topk
        self.scale = Float64(1) / sqrt(Float64(D))

        self.q_host = List(length=self.q_elems, fill=Float16(0))
        self.kv_host = List(length=self.kv_elems, fill=Float16(0))
        self.o_ref = List(length=self.q_elems, fill=Float32(0))
        self.qoff_host = List(length=self.batch + 1, fill=UInt32(0))
        self.clen_host = List(length=self.batch, fill=UInt32(0))
        self.lut_host = List(length=lut_elems, fill=UInt32(0))
        self.sel_host = List(length=self.sel_elems, fill=Int32(0))
        var q_elems = self.q_elems
        self.o_host = List(
            length=Self.N_OUT,
            fill_with=lambda (_i: Int) {q_elems} -> List[Float16]: List(
                length=q_elems, fill=nan[DType.float16]()
            ),
        )
        self.o_dev = List[DeviceBuffer[DType.float16]]()
        for _ in range(Self.N_OUT):
            self.o_dev.append(ctx.enqueue_create_buffer[.float16](self.q_elems))
        self.q_dev = ctx.enqueue_create_buffer[.float16](self.q_elems)
        self.kv_dev = ctx.enqueue_create_buffer[.float16](self.kv_elems)
        self.qoff_dev = ctx.enqueue_create_buffer[.uint32](self.batch + 1)
        self.clen_dev = ctx.enqueue_create_buffer[.uint32](self.batch)
        self.lut_dev = ctx.enqueue_create_buffer[.uint32](lut_elems)
        self.sel_dev = ctx.enqueue_create_buffer[.int32](self.sel_elems)

        var rng = Rng(seed)
        for i in range(self.q_elems):
            self.q_host[i] = Float16(2 * rng.next_sym())
        for i in range(self.kv_elems):
            self.kv_host[i] = Float16(rng.next_sym())

        var next_page = total_pages
        var q0 = 0
        self.qoff_host[0] = UInt32(0)
        for b in range(self.batch):
            var seqlen_k = seqs[b].cache_len + seqs[b].q_len
            var num_blocks = (seqlen_k + BLK - 1) // BLK
            var lut_row = b * self.max_pages_per_seq
            self.qoff_host[b + 1] = UInt32(q0 + seqs[b].q_len)
            self.clen_host[b] = UInt32(seqs[b].cache_len)
            for p in range(num_blocks):
                next_page -= 1
                self.lut_host[lut_row + p] = UInt32(next_page)
            var last = Int(self.lut_host[lut_row + num_blocks - 1])
            for r in range(seqlen_k - (num_blocks - 1) * BLK, BLK):
                for kvi in range(2):
                    for e in range(n_kv_heads * D):
                        self.kv_host[
                            last * page_elems
                            + (kvi * BLK + r) * n_kv_heads * D
                            + e
                        ] = nan[DType.float16]()
            for i in range(seqs[b].q_len):
                for kh in range(n_kv_heads):
                    fill_selection(
                        rng,
                        self.sel_row(kh, q0 + i),
                        topk,
                        seqs[b].cache_len + i,
                        num_blocks,
                        dirty,
                    )
            q0 += seqs[b].q_len

    def sel_row(
        mut self, kh: Int, tok: Int
    ) -> Pointer[Int32, MutUnsafeAnyOrigin]:
        """Returns kv head `kh`'s selection row for launch token `tok`."""
        return self.sel_host.unsafe_ptr().unsafe_offset(
            (kh * self.total_q + tok) * self.topk
        )

    def upload(mut self, ctx: DeviceContext) raises:
        """Computes the reference from the final selection and copies the
        inputs and the NaN-filled outputs to the device."""
        msa_ref_f64(
            self.q_host.unsafe_ptr(),
            self.kv_host.unsafe_ptr(),
            self.o_ref.unsafe_ptr(),
            self.lut_host.unsafe_ptr(),
            self.sel_host.unsafe_ptr(),
            self.seqs,
            self.group,
            self.n_kv_heads,
            self.topk,
            self.total_q,
            self.max_pages_per_seq,
            self.scale,
        )
        ctx.enqueue_copy(self.q_dev, self.q_host)
        ctx.enqueue_copy(self.kv_dev, self.kv_host)
        ctx.enqueue_copy(self.qoff_dev, self.qoff_host)
        ctx.enqueue_copy(self.clen_dev, self.clen_host)
        ctx.enqueue_copy(self.lut_dev, self.lut_host)
        ctx.enqueue_copy(self.sel_dev, self.sel_host)
        for i in range(Self.N_OUT):
            ctx.enqueue_copy(self.o_dev[i], self.o_host[i])
        ctx.synchronize()

    def out_ptr(mut self, i: Int) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return self.o_dev[i].unsafe_ptr().as_unsafe_any_origin()

    def download(mut self, ctx: DeviceContext, n_out: Int) raises:
        """Copies back the first `n_out` outputs."""
        for i in range(n_out):
            ctx.enqueue_copy(self.o_host[i], self.o_dev[i])
        ctx.synchronize()

    def out(self, i: Int, idx: Int) -> Float16:
        return self.o_host[i][idx]

    def check(self, with_unsplit: Bool) -> MsaCheck:
        """Compares output 0 with the reference, outputs 1 and 2 with output
        0 bitwise, and, `with_unsplit`, output 3 with output 0 bitwise."""
        var c = MsaCheck(Float32(0), Float32(0), True, True, 0, 0)
        for i in range(self.q_elems):
            var got = self.out(0, i).cast[.float32]()
            var want = self.o_ref[i]
            if got != got:
                c.finite = False
            if abs(got - want) > c.err:
                c.worst = i
            c.err = max(c.err, abs(got - want))
            c.ref_max = max(c.ref_max, abs(want))
            var bits = self.out(0, i).to_bits()
            if (
                bits != self.out(1, i).to_bits()
                or bits != self.out(2, i).to_bits()
            ):
                c.det_ok = False
            if with_unsplit:
                var unsplit = self.out(3, i)
                if unsplit != unsplit:
                    c.finite = False
                if bits != unsplit.to_bits():
                    c.n_vs_unsplit += 1
        return c^

    def print_failure(self, c: MsaCheck):
        """Prints the worst element and the first rows outside 1e-2."""
        var H = self.group * self.n_kv_heads
        var hd = c.worst % (H * D)
        var n_bad = 0
        var line = String("    bad rows (tok,head):")
        var shown = 0
        for t in range(self.total_q):
            for hh in range(H):
                var bad = False
                for d in range(D):
                    var i = (t * H + hh) * D + d
                    if not (
                        abs(self.out(0, i).cast[.float32]() - self.o_ref[i])
                        <= 0.01
                    ):
                        bad = True
                        n_bad += 1
                if bad and shown < 24:
                    line += String(" ", t, ",", hh)
                    shown += 1
        print(
            "    worst idx=",
            c.worst,
            " tok=",
            c.worst // (H * D),
            " head=",
            hd // D,
            " d=",
            hd % D,
            " got=",
            self.out(0, c.worst),
            " serial=",
            self.out(2, c.worst),
            " ref=",
            self.o_ref[c.worst],
            " q=",
            self.q_host[c.worst],
            " n_bad=",
            n_bad,
            " of ",
            self.q_elems,
        )
        print(line)


comptime POISON = Float32(3.0e38)


def f16_rne(x: Float64) -> Float64:
    """`x` rounded to fp16, nearest even, saturating at 65504 as the
    matrix unit does."""
    if x == 0:
        return 0
    var a = abs(x)
    if a >= 65504:
        return 65504.0 if x > 0 else -65504.0
    var q = 2.0**-24
    var e = 2.0**-14
    while e * 2 <= a:
        e *= 2
    if a >= 2.0**-14:
        q = e * 2.0**-10
    var r = a / q
    var f = Float64(Int(r))
    var d = r - f
    if d > 0.5 or (d == 0.5 and Int(f) % 2 == 1):
        f += 1
    var y = f * q
    return y if x > 0 else -y


def e4m3_value(code: Int) -> Float64:
    var s = -1.0 if code & 0x80 else 1.0
    var e = (code >> 3) & 15
    var m = Float64(code & 7)
    if e == 0:
        return s * m / 8 * 2.0**-6
    return s * (1 + m / 8) * 2.0 ** (e - 7)


def e4m3_f32(code: Int) -> Float32:
    return bitcast[DType.float8_e4m3fn](UInt8(code)).cast[DType.float32]()


def parent_nvfp4(nib: Int, sf: Int) -> UInt8:
    """The parent's NVFP4 dequant (`e4m3_magnitude_lut`, then the nibble's
    sign ORed in), with the host's stdlib cast."""
    var mags = SIMD[DType.float32, 8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    var lut = bitcast[DType.uint8, 8](
        (mags * e4m3_f32(sf)).cast[DType.float8_e4m3fn]()
    )
    return lut[nib & 7] | (UInt8(0x80) if nib & 8 else UInt8(0))


comptime E2M1 = SIMD[DType.float64, 8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


struct Inputs[DT: Int](Movable):
    """Values and their bytes: q [total_q, H, D], K flat [keys, D]. NVFP4 K
    also keeps its packed bytes [keys, D / 2] and scale bytes [keys, D / 16];
    its bytes and values are the parent's dequantized e4m3."""

    var qv: List[Float64]
    var kv: List[Float64]
    var qb: List[UInt8]
    var kb: List[UInt8]
    var kp: List[UInt8]
    var ks: List[UInt8]
    var cover: List[Int]
    """NVFP4 elements: half-step ties, saturating, subnormal, -0."""

    def __init__(out self, nq: Int, nk: Int, D: Int, seed: UInt32):
        self.qv = List[Float64](length=nq, fill=0)
        self.kv = List[Float64](length=nk, fill=0)
        comptime ESZ = msa_esz(Self.DT)
        comptime FP4 = Self.DT == KDT_NVFP4
        self.qb = List[UInt8](length=nq * ESZ, fill=0)
        self.kb = List[UInt8](length=nk * ESZ, fill=0)
        self.kp = List[UInt8](length=nk // 2 if FP4 else 0, fill=0)
        self.ks = List[UInt8](length=nk // 16 if FP4 else 0, fill=0)
        self.cover = List[Int](length=4, fill=0)
        var rng = Rng(seed)
        for i in range(nq + nk):
            var v: Float64
            var lo: UInt8
            var hi: UInt8 = 0
            comptime if Self.DT == KDT_BF16:
                # Every mantissa bit, magnitudes in [2^-8, 2): exact in
                # fp16, and the fp64 dot of 128 of them stays exact.
                var r = rng.next_u32()
                var bits = (r & 0x807F) | ((119 + (r >> 8) % 9) << 7)
                v = Float64(bitcast[DType.float32](bits << 16))
                lo = UInt8(bits & 0xFF)
                hi = UInt8((bits >> 8) & 0xFF)
            elif Self.DT == KDT_F16:
                # Every mantissa bit, magnitudes in [2^-8, 2): the fp64 dot
                # of 128 of them stays exact.
                var r = rng.next_u32()
                var bits = (r & 0x83FF) | ((7 + (r >> 10) % 9) << 10)
                v = Float64(bitcast[DType.float16](UInt16(bits)))
                lo = UInt8(bits & 0xFF)
                hi = UInt8((bits >> 8) & 0xFF)
            else:
                comptime if FP4:
                    if i >= nq:
                        break
                var code = Int(rng.next_u32() % 128)
                code = (code & 0x07) | ((code >> 3) % 9) << 3
                code |= Int(rng.next_u32() & 0x80)
                v = e4m3_value(code)
                lo = UInt8(code)
            if i < nq:
                self.qv[i] = v
                self.qb[i * ESZ] = lo
                comptime if ESZ == 2:
                    self.qb[i * ESZ + 1] = hi
            else:
                var j = i - nq
                self.kv[j] = v
                self.kb[j * ESZ] = lo
                comptime if ESZ == 2:
                    self.kb[j * ESZ + 1] = hi
        comptime if FP4:
            self._nvfp4_keys(nk // D, D, rng)

    def _nvfp4_keys(mut self, keys: Int, D: Int, mut rng: Rng):
        """Each key is one kind: any nibble under any scale, half-step
        ties (odd significands under 0.5, 1.5 and 3), saturating products
        (4 and 6 under scales from 256), subnormal products (scales below
        2^-4), or mostly signed zeros. Scales of either sign; never the
        NaN codes, which the parent's writers do not produce."""
        for key in range(keys):
            var kind = Int(rng.next_u32() % 5)
            for g in range(D // 16):
                var r = Int(rng.next_u32())
                var sf: Int
                if kind == 1:
                    sf = ((r % 12 + 2) << 3) | (2 * (r >> 4) % 8 + 1)
                elif kind == 2:
                    sf = 0x70 + (r >> 4) % 15
                elif kind == 3:
                    sf = (r >> 4) % 0x18
                else:
                    sf = (r >> 4) % 0x7F
                if kind != 0 and (r >> 12) % 4 == 0:
                    sf |= 0x80
                if kind == 0:
                    sf |= Int((r >> 12) & 0x80)
                self.ks[key * (D // 16) + g] = UInt8(sf)
                for e in range(16):
                    var x = Int(rng.next_u32())
                    var nib = x % 16
                    if kind == 1:
                        nib = [1, 3, 5, 9, 11, 13][(x >> 4) % 6]
                    elif kind == 2:
                        nib = [6, 7, 14, 15, 5, 3][(x >> 4) % 6]
                    elif kind == 4 and (x >> 4) % 4 != 0:
                        nib = 8 * ((x >> 6) % 2)
                    var d = key * D + g * 16 + e
                    var byte = parent_nvfp4(nib, sf)
                    self.kb[d] = byte
                    self.kv[d] = e4m3_value(Int(byte))
                    if e % 2 == 0:
                        self.kp[d // 2] = UInt8(nib)
                    else:
                        self.kp[d // 2] |= UInt8(nib << 4)
                    var p = abs(Float64(e4m3_f32(sf)) * E2M1[nib & 7])
                    if p > 448:
                        self.cover[1] += 1
                    elif p > 0 and p < 2.0**-6:
                        self.cover[2] += 1
                    if p > 0 and p <= 448:
                        var e2 = 2.0**-6
                        while e2 * 2 <= p:
                            e2 *= 2
                        var t = p / (2.0**-9 if p < 2.0**-6 else e2 / 8)
                        if t - Float64(Int(t)) == 0.5:
                            self.cover[0] += 1
                    if byte == 0x80:
                        self.cover[3] += 1


def lay_out(
    src: List[UInt8],
    RB: Int,
    BS: Int,
    cro: List[Int],
    paged: Bool,
    mp: Int,
    forward: Bool,
    stride: Int,
    off: Int,
    slack: Int = 256,
) -> Tuple[List[UInt8], List[Int32]]:
    """A cache of `RB`-byte rows and its row table: flat (each request's
    first row, `[batch + 1]`), or paged (`[batch, mp]`, a block a page at
    byte `page * stride + off`, pages in reverse order or, `forward`, from
    page 1 on; the rest of every page 0x7F). Flat leaves `slack` bytes
    past the last row."""
    var batch = len(cro) - 1
    if not paged:
        var flat = src.copy()
        for _ in range(slack):
            flat.append(0x7F)
        var tab = List[Int32](length=batch + 1, fill=0)
        for b in range(batch + 1):
            tab[b] = Int32(cro[b])
        return (flat^, tab^)
    var npg = 0
    for b in range(batch):
        npg += ceildiv(cro[b + 1] - cro[b], BS)
    var pool = List[UInt8](length=(npg + 1) * stride + 256, fill=0x7F)
    var tab = List[Int32](length=max(batch * mp, 1), fill=0)
    var j = 0
    for b in range(batch):
        var nk = cro[b + 1] - cro[b]
        for blk in range(ceildiv(nk, BS)):
            var page = j + 1 if forward else npg - 1 - j
            j += 1
            tab[b * mp + blk] = Int32(page)
            for r in range(min(BS, nk - blk * BS)):
                var s0 = (cro[b] + blk * BS + r) * RB
                var d0 = page * stride + off + r * RB
                for i in range(RB):
                    pool[d0 + i] = src[s0 + i]
    return (pool^, tab^)


def upload[
    dt: DType, //
](
    ctx: DeviceContext, vals: List[Scalar[dt]], min_len: Int = 1
) raises -> DeviceBuffer[dt]:
    """A device copy of `vals`, padded to at least `min_len` elements."""
    var n = max(len(vals), min_len)
    var h = ctx.enqueue_create_host_buffer[dt](n)
    ctx.synchronize()
    for i in range(len(vals)):
        h[i] = vals[i]
    var d = ctx.enqueue_create_buffer[dt](n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


def download[
    dt: DType, //
](ctx: DeviceContext, d: DeviceBuffer[dt], n: Int) raises -> List[Scalar[dt]]:
    """The `n` elements of `d` (its whole length)."""
    var h = ctx.enqueue_create_host_buffer[dt](n)
    ctx.enqueue_copy(h, d)
    ctx.synchronize()
    var res = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        res[i] = h[i]
    return res^


def addr[dt: DType, //](mut d: DeviceBuffer[dt]) -> UPtr:
    return d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()


struct KLayout(Movable):
    """An index-K cache as the device holds it: the pool and its row table
    (flat: each request's first row; paged: the page table), NVFP4's scale
    pool and table, and the paged strides and offsets."""

    var pool: List[UInt8]
    var rows: List[Int32]
    var scales: List[UInt8]
    var srows: List[Int32]
    var max_pages: Int
    var stride: Int
    var offset: Int
    var sstride: Int
    var soffset: Int

    def __init__(
        out self,
        var pool: List[UInt8],
        var rows: List[Int32],
        var scales: List[UInt8],
        var srows: List[Int32],
        max_pages: Int,
        stride: Int,
        offset: Int,
        sstride: Int,
        soffset: Int,
    ):
        self.pool = pool^
        self.rows = rows^
        self.scales = scales^
        self.srows = srows^
        self.max_pages = max_pages
        self.stride = stride
        self.offset = offset
        self.sstride = sstride
        self.soffset = soffset


struct Case[DT: Int](Movable):
    """A ragged batch, its inputs and the model's scores `[H, total_q,
    max_num_blocks]` (poison past each row's blocks)."""

    var H: Int
    var D: Int
    var BS: Int
    var prefixes: List[Int]
    var iro: List[Int]
    var cro: List[Int]
    var batch: Int
    var total_q: Int
    var maxq: Int
    var mnb: Int
    var inp: Inputs[Self.DT]
    var sm: Float32
    var model: List[Float32]
    var nb: List[Int]
    """Blocks of row `h * total_q + t`."""

    def __init__(
        out self,
        H: Int,
        D: Int,
        BS: Int,
        extends: List[Int],
        prefixes: List[Int],
        init: Int,
        local_: Int,
        seed: UInt32 = 7,
        mnb_min: Int = 1,
    ):
        self.H = H
        self.D = D
        self.BS = BS
        self.prefixes = prefixes.copy()
        self.batch = len(extends)
        self.iro = List[Int](length=self.batch + 1, fill=0)
        self.cro = List[Int](length=self.batch + 1, fill=0)
        self.maxq = 0
        self.mnb = mnb_min
        for b in range(self.batch):
            self.iro[b + 1] = self.iro[b] + extends[b]
            self.cro[b + 1] = self.cro[b] + prefixes[b] + extends[b]
            self.maxq = max(self.maxq, extends[b])
            self.mnb = max(self.mnb, ceildiv(prefixes[b] + extends[b], BS))
        self.total_q = self.iro[self.batch]
        self.inp = Inputs[Self.DT](
            self.total_q * H * D, self.cro[self.batch] * D, D, seed
        )
        self.sm = Float32(1) / sqrt(Float32(D))
        self.model = List[Float32](
            length=H * self.total_q * self.mnb, fill=POISON
        )
        self.nb = List[Int](length=H * self.total_q, fill=0)
        var scale = self.scale()
        var kscale = 2.0**-8 if msa_k_scaled(Self.DT) else 1.0
        for b in range(self.batch):
            for t in range(self.iro[b], self.iro[b + 1]):
                var nk = prefixes[b] + (t - self.iro[b]) + 1
                var nb = ceildiv(nk, BS)
                for h in range(H):
                    var row = h * self.total_q + t
                    self.nb[row] = nb
                    for blk in range(nb):
                        var m16 = Float64(-1.0e300)
                        for key in range(blk * BS, min(nk, blk * BS + BS)):
                            var dot = Float64(0)
                            var qo = (t * H + h) * D
                            var ko = (self.cro[b] + key) * D
                            for d in range(D):
                                dot += self.inp.qv[qo + d] * self.inp.kv[ko + d]
                            m16 = max(m16, f16_rne(dot * kscale))
                        var cur = Float32(m16) * scale
                        if blk < init:
                            cur = 1.0e30
                        if blk >= max(0, nb - local_):
                            cur = 1.0e29
                        self.model[row * self.mnb + blk] = cur

    def scale(self) -> Float32:
        """The scale the device applies: sm_scale, times 2^8 for e4m3 K
        (which enters scaled by 2^-8)."""
        return self.sm * Float32(256.0 if msa_k_scaled(Self.DT) else 1.0)

    def layout(self, paged: Bool) -> KLayout:
        """The cache, flat or paged. A paged cache puts each block on its
        own page, in reverse order, in the second half of a page (as a K/V
        pair would), the rest of the page NaN/huge bytes; NVFP4 scales sit
        under their own page table (forward order, the last third of a
        page). A flat NVFP4 cache is sized exactly."""
        comptime FP4 = Self.DT == KDT_NVFP4
        comptime ESZ = msa_esz(Self.DT)
        var RB = self.D // 2 if FP4 else self.D * ESZ
        var SB = self.D // 16
        var BS = self.BS
        var mp = self.mnb if paged else 0
        var kl = lay_out(
            self.inp.kp.copy() if FP4 else self.inp.kb.copy(),
            RB,
            BS,
            self.cro,
            paged,
            mp,
            False,
            2 * BS * RB,
            BS * RB,
            0 if FP4 else 256,
        )
        var sl = (List[UInt8](), List[Int32]())
        comptime if FP4:
            sl = lay_out(
                self.inp.ks,
                SB,
                BS,
                self.cro,
                paged,
                mp,
                True,
                3 * BS * SB,
                2 * BS * SB,
                0,
            )
        return KLayout(
            kl[0].copy(),
            kl[1].copy(),
            sl[0].copy(),
            sl[1].copy(),
            mp,
            2 * BS * RB,
            BS * RB,
            3 * BS * SB,
            2 * BS * SB,
        )

    def topk(self, k: Int) -> List[Int32]:
        """Each row's top-`k` blocks of the model: strict insertion over
        ascending blocks, so ties keep the smaller block; then -1."""
        var res = List[Int32](length=len(self.nb) * k, fill=-1)
        for row in range(len(self.nb)):
            var tv = List[Float32](length=k, fill=Float32.min)
            var ti = List[Int](length=k, fill=-1)
            for blk in range(self.nb[row]):
                var x = self.model[row * self.mnb + blk]
                var j = k
                while j > 0 and x > tv[j - 1]:
                    j -= 1
                if j < k:
                    var i = k - 1
                    while i > j:
                        tv[i] = tv[i - 1]
                        ti[i] = ti[i - 1]
                        i -= 1
                    tv[j] = x
                    ti[j] = blk
            for j in range(k):
                res[row * k + j] = Int32(ti[j])
        return res^

    def score_errors(self, got: List[UInt32], what: String) -> Int:
        """Scores off the model bitwise, and slots past a row's blocks
        that lost their poison."""
        var bad = 0
        for row in range(len(self.nb)):
            for blk in range(self.mnb):
                var want = POISON
                if blk < self.nb[row]:
                    want = self.model[row * self.mnb + blk]
                var g = got[row * self.mnb + blk]
                if g != bitcast[DType.uint32](want):
                    bad += 1
                    if bad <= 6:
                        print(
                            "  ",
                            what,
                            "row",
                            row,
                            "blk",
                            blk,
                            "got",
                            bitcast[DType.float32](g),
                            "want",
                            want,
                        )
        return bad


def index_errors(
    got: List[Int32], want: List[Int32], k: Int, what: String
) -> Int:
    """Entries of `got` off `want`, both `[rows, k]`."""
    var bad = 0
    for i in range(len(want)):
        if got[i] != want[i]:
            bad += 1
            if bad <= 6:
                print(
                    "  ",
                    what,
                    "row",
                    i // k,
                    "j",
                    i % k,
                    "got",
                    got[i],
                    "want",
                    want[i],
                )
    return bad
