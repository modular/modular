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
"""Device helpers of the MSA sparse indexer's scorer and select kernels
(`msa_indexer`).

For index head `h`, query `t` and key block `blk`:

```text
score = sm_scale * max over keys k in blk, k < num_keys(t), of q[t, h] . k
num_keys(t) = prefix_lens[b] + (t - iro[b]) + 1
```

then the first `init` blocks forced to 1e30 and the last `local` to 1e29,
and either every score written, or each row's top-k kept (ties to the
smaller block).

A unit is `N` folded query rows (`row = t * H + h`, as `q[t, h, :]` lies)
of one request against one chunk of its key blocks. Per block:

```text
lanes   convert   K rows -> fp16 LHS croutons [BS, D]
matrix  S^T       [BS keys, N rows] = K . Wq, Wq = q^T built once a unit
lanes   max       per row over the block's keys (vertical), masked on the
                  diagonal; scaled, forced, then written or inserted
```

Keys on the LHS rows keep K in the row-pair interleave a row pair loads
into, and make the max over keys a vertical max: one fp32 vector then
holds 32 query rows. Lane `l` owns the column groups `g = l (mod 4)`; its
state (header, per-column bounds, top-k) lives in its own VTCM slot.

The product is one fp16 rounding of the dot (the scale and everything
after it is fp32), so scores agree with an fp32 reference to the fp16
step of the dot. e4m3 K enters scaled by 2^-8 (exact; the kernel scales
sm_scale back), which also keeps large dots inside fp16 range. NVFP4 K
(under e4m3 Q) is first dequantized to the e4m3 bytes the parent's prepass
writes, then enters as e4m3 K does.

Every function holding vector code is `@inline(.never)` and marked
``@__llvm_metadata(`llvm.hexagon_hvx`)``, so no vector code reaches the
matrix thread or the kernels' scalar bodies.
"""

from algorithm.bisect import bisect_right
from std.bit import count_leading_zeros, count_trailing_zeros
from std.builtin.globals import global_constant
from std.math import iota, max as vmax, min as vmin
from std.memory import bitcast, stack_allocation
from std.sys.intrinsics import llvm_intrinsic
from std.utils import StaticTuple

from qaic_max.hmx import HMXMatmulDims, hmx_crouton_matmul_16b
from qaic_max.target import HVX_VECTOR_SIZE

comptime UPtr = Pointer[UInt8, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]

comptime MODE_SCORE = 0
"""Every block's score into the score rows."""
comptime MODE_DIRECT = 1
"""Each row's top-k (at most `REG_TOPK`) over one key chunk, into
`out_idxs`."""
comptime MODE_PARTIAL = 2
"""Each chunk's top-k candidates into the score rows, then merged."""
comptime REG_TOPK = 16

comptime KDT_BF16 = 0
comptime KDT_E4M3 = 1
comptime KDT_NVFP4 = 2
comptime KDT_F16 = 3
"""Index-Q and index-K in fp16: the matrix unit's own operand type, so a
block only moves into croutons."""

comptime FORCE_INIT = Float32(1.0e30)
comptime FORCE_LOCAL = Float32(1.0e29)

comptime CR = 1024
"""Elements (fp16) per crouton."""

# Header words of a lane's state.
comptime W_LIVE = 0
comptime W_B = 1
comptime W_I0 = 2
comptime W_U0 = 3
comptime W_NQ = 4
comptime W_PL = 5
comptime W_CS = 6
comptime W_CE = 7
comptime W_T = 8
comptime W_KEND = 9
comptime W_Z = 10
comptime W_KMIN = 16
"""Plus the local group: its least live key count."""
comptime W_KMAX = 32
"""Plus the local group: its greatest key count (0: no live row)."""
comptime SCR = 256
"""Two vectors of scratch in the header."""
comptime HDR = 512

# Vectors of a local group, 128 bytes each.
comptime G_NK = 0
comptime G_WE = 1
comptime G_LS = 2
comptime G_MX = 3
comptime G_TV = 4
comptime G_TI = G_TV + REG_TOPK
comptime G_VECS = G_TI + REG_TOPK

comptime F32x32 = SIMD[DType.float32, 32]
comptime I32x32 = SIMD[DType.int32, 32]
comptime F16x64 = SIMD[DType.float16, 64]
comptime I16x64 = SIMD[DType.int16, 64]


def msa_q_dt(DT: Int) -> Int:
    """Q's element type under K's: e4m3 for NVFP4 K."""
    return KDT_E4M3 if DT == KDT_NVFP4 else DT


def msa_esz(DT: Int) -> Int:
    """Bytes of an index-Q element, and of an index-K element but NVFP4's."""
    return 2 if DT == KDT_BF16 or DT == KDT_F16 else 1


def msa_k_scaled(DT: Int) -> Bool:
    """K enters the product scaled by 2^-8 (e4m3, and NVFP4 as e4m3)."""
    return DT == KDT_E4M3 or DT == KDT_NVFP4


def msa_kblk_bytes(DT: Int, D: Int, BS: Int) -> Int:
    """A K block's bytes, NVFP4 scales excluded."""
    if DT == KDT_NVFP4:
        return BS * D // 2
    return BS * D * msa_esz(DT)


def msa_kl(DT: Int, D: Int, BS: Int) -> Int:
    """K blocks one group's DMAs move: up to 64 KiB and four blocks, so
    several DMAs are in flight while the issuer waits."""
    return max(1, min(4, 65536 // msa_kblk_bytes(DT, D, BS)))


def msa_kraw_bytes(DT: Int, D: Int, BS: Int) -> Int:
    """A raw K slot: `msa_kl` blocks, then for NVFP4 their scale rows."""
    var sc = BS * D // 16 if DT == KDT_NVFP4 else 0
    return msa_kl(DT, D, BS) * (msa_kblk_bytes(DT, D, BS) + sc)


def msa_groups(N: Int) -> Int:
    """Column groups a lane owns at most."""
    return (N // 32 + 3) // 4


def msa_state_bytes(N: Int) -> Int:
    return HDR + msa_groups(N) * G_VECS * 128


@inline(.always)
def _hdr(st: UPtr) -> I32Ptr:
    return st.unsafe_bitcast[Int32]()


@inline(.always)
def _gvec(st: UPtr, i: Int, v: Int) -> UPtr:
    return st.unsafe_offset(HDR + (i * G_VECS + v) * 128)


@inline(.always)
def _ld(p: UPtr) -> I32x32:
    return bitcast[DType.int32, 32](p.unsafe_load[width=128, alignment=128]())


@inline(.always)
def _st(p: UPtr, v: I32x32):
    p.unsafe_store[alignment=128](bitcast[DType.uint8, 128](v))


@inline(.always)
def _vshuff(vu: I32x32, vv: I32x32, rt: Int32) -> SIMD[DType.int32, 64]:
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[DType.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@inline(.always)
def _shuffle_transpose[
    N: Int, BYTES: Int
](mut r: Array[SIMD[DType.int32, 32], N]):
    """Transposes `N` vectors of `N` elements of `BYTES` bytes by perfect
    shuffles: each of `log2(N)` stages interleaves row `i` with row
    `i + N / 2` into rows `2i` and `2i + 1`."""
    comptime assert N * BYTES == 128, "a row is one vector"
    comptime assert N == 16 or N == 32
    comptime STAGES = 4 if N == 16 else 5
    comptime for _ in range(STAGES):
        var t = Array[SIMD[DType.int32, 32], N](uninitialized=True)
        comptime for i in range(N // 2):
            var pr = _vshuff(r[i + N // 2], r[i], Int32(-BYTES))
            t[2 * i] = pr.slice[32, offset=0]()
            t[2 * i + 1] = pr.slice[32, offset=32]()
        r = t^


# ===----------------------------------------------------------------------=== #
# Units
# ===----------------------------------------------------------------------=== #


def msa_slice[
    H: Int, N: Int, BS: Int
](ticket: Int, iro: I32Ptr, pre: I32Ptr, batch: Int, nch: Int) -> StaticTuple[
    Int, 12
]:
    """Ticket `ticket`'s unit: (live, b, i0, u0, nq, pl, cs, ce, T, kend,
    z, tiles). Tickets run query-tile major, deepest tile of every request
    first."""
    comptime NQ = N // H
    var per = batch * nch
    var qr = ticket // per
    var b = (ticket // nch) % batch
    var z = ticket % nch
    var i0 = Int(iro.unsafe_offset(b)[])
    var e = Int(iro.unsafe_offset(b + 1)[]) - i0
    var tiles = (e + NQ - 1) // NQ
    var r = StaticTuple[Int, 12](fill=0)
    if qr >= tiles:
        return r
    var u0 = (tiles - 1 - qr) * NQ
    var nq = min(e - u0, NQ)
    var pl = Int(pre.unsafe_offset(b)[])
    var mb = (pl + u0 + nq + BS - 1) // BS
    var cb = (mb + nch - 1) // nch
    var cs = z * cb
    var ce = min(cs + cb, mb)
    r[0] = 1
    r[1] = b
    r[2] = i0
    r[3] = u0
    r[4] = nq
    r[5] = pl
    r[6] = cs
    r[7] = ce
    r[8] = max(ce - cs, 0)
    r[9] = pl + e
    r[10] = z
    r[11] = tiles
    return r


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def unit_vecs[
    H: Int, N: Int, BS: Int, MODE: Int
](st: UPtr, lane: Int, lanes: Int, local_: Int):
    """Per owned group: each column's key count, write end and local
    start, and the top-k seeds."""
    comptime assert (
        msa_groups(N) <= W_KMAX - W_KMIN
    ), "a lane's per-group key bounds fit between W_KMIN and W_KMAX"
    var hd = _hdr(st)
    var nq = Int(hd.unsafe_offset(W_NQ)[])
    var base = Int(hd.unsafe_offset(W_PL)[]) + Int(hd.unsafe_offset(W_U0)[]) + 1
    var ce = Int(hd.unsafe_offset(W_CE)[])
    var ncols = nq * H
    var i = 0
    for g in range(lane, N // 32, lanes):
        var c = iota[DType.int32, 32](Int32(g * 32))
        var live = c.lt(I32x32(Int32(ncols)))
        var nk = live.select(I32x32(Int32(base)) + c // Int32(H), I32x32(0))
        var nb = (nk + Int32(BS - 1)) // Int32(BS)
        var we = vmin(nb, I32x32(Int32(ce)))
        var ls = vmax(nb - Int32(local_), I32x32(0))
        _st(_gvec(st, i, G_NK), nk)
        _st(_gvec(st, i, G_WE), we)
        _st(_gvec(st, i, G_LS), ls)
        var c0 = g * 32
        var clast = min(ncols, c0 + 32) - 1
        if clast >= c0:
            hd.unsafe_offset(W_KMIN + i)[] = Int32(base + c0 // H)
            hd.unsafe_offset(W_KMAX + i)[] = Int32(base + clast // H)
        else:
            hd.unsafe_offset(W_KMIN + i)[] = 0
            hd.unsafe_offset(W_KMAX + i)[] = 0
        comptime if MODE != MODE_SCORE:
            comptime for j in range(REG_TOPK):
                _gvec(st, i, G_TV + j).unsafe_bitcast[Float32]().unsafe_store[
                    alignment=128
                ](F32x32(Float32.min))
                _st(_gvec(st, i, G_TI + j), I32x32(-1))
        i += 1


# ===----------------------------------------------------------------------=== #
# Conversions to fp16
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _f16_to_f32(v: SIMD[DType.float16, 32]) -> F32x32:
    """fp16 to fp32 in integer ops, exact for every input (zeros,
    subnormals, infinities); the vector cast is not."""
    var h = bitcast[DType.uint16, 32](v).cast[DType.int32]()
    var sign = (h & 0x8000) << 16
    var e = (h >> 10) & 0x1F
    var m = h & 0x3FF
    var normal = ((e + 112) << 23) | (m << 13)
    var special = I32x32(0x7F800000) | (m << 13)
    # A subnormal m 2^-24 with leading bit p normalizes to 2^(p-24).
    var p = I32x32(31) - count_leading_zeros(m)
    var sub = ((p + 103) << 23) | ((m << (I32x32(23) - p)) & 0x7FFFFF)
    var mag = e.eq(0).select(m.eq(0).select(I32x32(0), sub), normal)
    mag = e.eq(31).select(special, mag)
    return bitcast[DType.float32, 32](sign | mag)


@inline(.always)
def _bf16_to_f16(v: I32x32) -> F16x64:
    """64 bf16 values to fp16, rounding to nearest even."""
    var u = bitcast[DType.uint16, 64](v).cast[DType.uint32]() << 16
    return bitcast[DType.float32, 64](u).cast[DType.float16]()


@inline(.always)
def _e4m3_to_f16(v: I32x32) -> SIMD[DType.float16, 128]:
    """128 e4m3 values to fp16, scaled by 2^-8: the sign, then exponent and
    mantissa moved under fp16's (exact, subnormals included)."""
    var u = bitcast[DType.uint8, 128](v).cast[DType.uint16]()
    return bitcast[DType.float16, 128](
        ((u << 8) & 0x8000) | ((u << 7) & 0x3F80)
    )


@inline(.always)
def _f16_vec(x: F16x64) -> I32x32:
    return bitcast[DType.int32, 32](x)


@inline(.always)
def _e4m3_half(v: I32x32, half: Int) -> I32x32:
    """Bytes `64 * half ..` of 128 e4m3 values as 64 fp16, scaled by
    2^-8."""
    var f = _e4m3_to_f16(v)
    return _f16_vec(
        f.slice[64, offset=0]() if half == 0 else f.slice[64, offset=64]()
    )


def _e2m1_e4m3(n: I32x32, s: I32x32) -> I32x32:
    """The parent's NVFP4 dequant of nibble `n` under scale byte `s`:
    `e4m3_rne_satfinite(e2m1(n & 7) * e4m3(s))` with the nibble's sign ORed
    in, in integer ops only.

    The product is `P * 2^e0` exactly, `P` = the e2m1 magnitude in halves
    times the scale's significand (at most 8 bits). Rounding keeps
    `max(bitlen(P) - 4, -9 - e0)` fewer low bits (the e4m3 mantissa, or the
    subnormal step 2^-9), to nearest even; the byte is then the quantum's
    exponent field plus the rounded significand, whose carry into the next
    binade is the same addition. Past 448 it saturates. A product that is,
    or rounds to, zero keeps only the signs (-0 as the parent has it). A NaN
    scale gives the parent's NaN byte, 0x7F with only the nibble's sign."""
    var c = n & 7
    var mm = c.lt(I32x32(2)).select(
        c, ((c & 1) | 2) << (vmax(c >> 1, I32x32(1)) - 1)
    )
    var ex = (s >> 3) & 15
    var sig = ex.eq(I32x32(0)).select(s & 7, (s & 7) | 8)
    var e0 = vmax(ex, I32x32(1)) - 11
    var p = mm * sig
    var bl = I32x32(32) - count_leading_zeros(p)
    var sh = vmax(bl - 4, I32x32(-9) - e0)
    var shp = vmax(sh, I32x32(1))
    var rr = (p + ((I32x32(1) << (shp - 1)) - 1) + ((p >> shp) & 1)) >> shp
    var r = sh.gt(I32x32(0)).select(rr, p << vmax(I32x32(0) - sh, I32x32(0)))
    var byte = (((e0 + sh + 10) << 3) + r) - 8
    byte = vmin(byte, I32x32(0x7E))
    byte = r.eq(I32x32(0)).select(I32x32(0), byte)
    byte |= ((s >> 7) | (n >> 3)) << 7
    return (s & 0x7F).eq(I32x32(0x7F)).select(((n & 8) << 4) | 0x7F, byte)


def _fp4_table() -> Array[UInt64, 256]:
    """Word `s` holds `_e2m1_e4m3(c, s)` in byte `c`, for every scale byte
    `s` and magnitude `c` < 8: the dequant without the nibble's sign."""
    var t = Array[UInt64, 256](fill=0)
    var i = iota[DType.int32, 32]()
    for v in range(64):
        var e = _e2m1_e4m3(i & 7, (i >> 3) + Int32(4 * v))
        for j in range(4):
            var w = UInt64(0)
            for c in range(8):
                w |= UInt64(Int(e[8 * j + c]) & 0xFF) << UInt64(8 * c)
            t[4 * v + j] = w
    return t^


comptime FP4_TABLE = _fp4_table()
"""Read-only data, read a word at a time by scalar loads."""


@inline(.always)
def _vlut32(
    idx: SIMD[DType.uint8, 128], tv: SIMD[DType.uint8, 128], rt: Int32
) -> SIMD[DType.uint8, 128]:
    return bitcast[DType.uint8, 128](
        llvm_intrinsic[
            "llvm.hexagon.V6.vlutvvb.128B", I32x32, has_side_effect=False
        ](bitcast[DType.int32, 32](idx), bitcast[DType.int32, 32](tv), rt)
    )


@inline(.always)
def _vlut32or(
    acc: SIMD[DType.uint8, 128],
    idx: SIMD[DType.uint8, 128],
    tv: SIMD[DType.uint8, 128],
    rt: Int32,
) -> SIMD[DType.uint8, 128]:
    return bitcast[DType.uint8, 128](
        llvm_intrinsic[
            "llvm.hexagon.V6.vlutvvb.oracc.128B",
            I32x32,
            has_side_effect=False,
        ](
            bitcast[DType.int32, 32](acc),
            bitcast[DType.int32, 32](idx),
            bitcast[DType.int32, 32](tv),
            rt,
        )
    )


@inline(.always)
def _fp4_stage(s0: UInt64, s1: UInt64, stg: UPtr):
    """Stages a row pair's 16 `FP4_TABLE` words at `stg`: group `g`'s (row
    `g // 8`) at byte `8 g`."""
    ref t = global_constant[FP4_TABLE]()
    var o = stg.unsafe_bitcast[UInt64]()
    comptime for g in range(8):
        o.unsafe_offset(g)[] = t[Int((s0 >> UInt64(8 * g)) & 0xFF)]
        o.unsafe_offset(8 + g)[] = t[Int((s1 >> UInt64(8 * g)) & 0xFF)]


@inline(.always)
def _fp4_lookup(
    pk: SIMD[DType.uint8, 128], nat: SIMD[DType.uint8, 128]
) -> SIMD[DType.uint8, 256]:
    """A row pair's 256 e4m3 bytes from its packed bytes and its staged
    128-entry table `nat`, entry `8 g + c` for group `g`, magnitude `c`:
    each element's entry with the nibble's sign ORed in.

    A `vlut32` pass with control `m` reads entries `32 m ..`, entry `k` at
    byte `2 (k % 64) + k // 64`, so the table goes in with its halves
    byte-interleaved."""
    var tv = nat.slice[64, offset=0]().interleave(nat.slice[64, offset=64]())
    var p16 = bitcast[DType.uint16, 64](pk)
    var mag = (pk & 7).interleave(
        bitcast[DType.uint8, 128]((p16 >> 4) & 0x0707)
    )
    var sgn = bitcast[DType.uint8, 128]((p16 << 4) & 0x8080).interleave(
        pk & 0x80
    )
    var rows = Array[SIMD[DType.uint8, 128], 2](uninitialized=True)
    comptime for r in range(2):
        var grp = SIMD[DType.uint8, 128](0)
        comptime for e in range(128):
            grp[e] = UInt8(r * 64 + (e // 16) * 8)
        var idx = mag.slice[128, offset=128 * r]() | grp
        var a = _vlut32(idx, tv, Int32(2 * r))
        a = _vlut32or(a, idx, tv, Int32(2 * r + 1))
        rows[r] = a | sgn.slice[128, offset=128 * r]()
    return rows[0].join(rows[1])


@inline(.always)
def _nvfp4_pair(
    pk: SIMD[DType.uint8, 128], s0: UInt64, s1: UInt64, stg: UPtr
) -> SIMD[DType.uint8, 256]:
    """Two NVFP4 rows of 128 elements (64 packed bytes each, element 0 in
    the low nibble; their eight scale bytes in `s0` and `s1`, group 0 in
    the low byte) as their 256 e4m3 bytes, by lookup in `FP4_TABLE`, the
    pair's table staged at `stg` (128 bytes, aligned, in VTCM)."""
    _fp4_stage(s0, s1, stg)
    return _fp4_lookup(pk, stg.unsafe_load[width=128, alignment=128]())


@inline(.always)
def _nvfp4_row(src: UPtr) -> SIMD[DType.uint8, 128]:
    """One NVFP4 row's 64 packed bytes, then 64 zero bytes. Read by word:
    a row may end its buffer, so no vector load may reach past it."""
    var w = src.unsafe_bitcast[UInt32]()
    var v = SIMD[DType.uint32, 32](0)
    comptime for i in range(16):
        v[i] = w.unsafe_offset(i)[]
    return bitcast[DType.uint8, 128](v)


@inline(.always)
def _row_f16[DT: Int, D: Int](src: UPtr, blk: Int, exact: Bool) -> I32x32:
    """Dims `64 * blk ..` of a row as 64 fp16; e4m3 times 2^8 when
    `exact`."""
    comptime if DT == KDT_BF16:
        return _f16_vec(_bf16_to_f16(_ld(src.unsafe_offset(blk * 128))))
    elif DT == KDT_F16:
        return _ld(src.unsafe_offset(blk * 128))
    else:
        var h = _e4m3_half(_ld(src.unsafe_offset((blk // 2) * 128)), blk % 2)
        if exact:
            return _f16_vec(bitcast[DType.float16, 64](h) * F16x64(256.0))
        return h


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def q_cvt[
    DT: Int, H: Int, D: Int, N: Int, EXACT: Bool = True
](wq: UPtr, q: UPtr, rows: Int, lane: Int, lanes: Int):
    """`Wq[d, c] = q[c, d]` for this lane's (group, 64-dim block) pairs:
    the vector of a dim pair holds word `c` = (q[c, 2j], q[c, 2j + 1]), a
    32 x 32 word transpose of 32 rows. Rows at or past `rows` are zero.
    An e4m3 Q enters scaled by 2^-8 unless `EXACT`."""
    comptime KB = D // 32
    comptime ESZ = msa_esz(DT)
    comptime NBLK = D // 64
    for item in range(lane, (N // 32) * NBLK, lanes):
        var g = item // NBLK
        var blk = item % NBLK
        if g * 32 >= rows:
            # A group past the unit's rows is zeros: no transpose. The
            # matrix unit reads every group, so stale data would not do.
            comptime for w in range(32):
                _st(
                    wq.unsafe_offset(
                        ((g * KB + 2 * blk + w // 16) * CR + (w % 16) * 64) * 2
                    ),
                    I32x32(0),
                )
            continue
        var r = Array[I32x32, 32](uninitialized=True)
        comptime for j in range(32):
            var row = g * 32 + j
            if row < rows:
                r[j] = _row_f16[DT, D](
                    q.unsafe_offset(row * D * ESZ), blk, EXACT
                )
            else:
                r[j] = I32x32(0)
        _shuffle_transpose[32, 4](r)
        comptime for w in range(32):
            _st(
                wq.unsafe_offset(
                    ((g * KB + 2 * blk + w // 16) * CR + (w % 16) * 64) * 2
                ),
                r[w],
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def k_cvt[
    DT: Int, D: Int, BS: Int
](
    klhs: UPtr,
    src: UPtr,
    ssrc: UPtr,
    stg: UPtr,
    valid: Int,
    lane: Int,
    lanes: Int,
):
    """This lane's key pairs of a block, `BS` rows from `src`, as LHS
    croutons [BS, D]; rows at or past `valid` are zero. NVFP4 rows are
    dequantized to e4m3 with their scale rows from `ssrc` (tables staged
    at `stg`), then converted as e4m3 rows are; a pair's packed bytes are
    one (unaligned) vector, and a lone last row's are read alone, so
    nothing past row `valid - 1` or its scale row is read."""
    comptime KB = D // 32
    comptime FP4 = DT == KDT_NVFP4
    comptime ESZ = msa_esz(DT)
    comptime RB = D // 2 if FP4 else D * ESZ
    comptime assert not FP4 or D == 128, "an NVFP4 row pair is one vector"
    for p in range(lane, BS // 2, lanes):
        var rb = p // 16
        var pv = (p % 16) * 128
        var r0 = src.unsafe_offset(2 * p * RB)
        var r1 = r0.unsafe_offset(RB)
        var ok0 = 2 * p < valid
        var ok1 = 2 * p + 1 < valid
        var q0 = I32x32(0)
        var q1 = I32x32(0)
        comptime if FP4:
            if ok0:
                var sp = (ssrc.unsafe_offset(2 * p * (D // 16))).unsafe_bitcast[
                    UInt64
                ]()
                var pk: SIMD[DType.uint8, 128]
                var s1 = UInt64(0)
                if ok1:
                    pk = r0.unsafe_load[width=128, alignment=1]()
                    s1 = sp.unsafe_offset(1)[]
                else:
                    pk = _nvfp4_row(r0)
                var e = _nvfp4_pair(pk, sp[], s1, stg)
                q0 = bitcast[DType.int32, 32](e.slice[128, offset=0]())
                if ok1:
                    q1 = bitcast[DType.int32, 32](e.slice[128, offset=128]())
        comptime for c in range(D // 64):
            var a: I32x32
            var b: I32x32
            comptime if FP4:
                a = _e4m3_half(q0, c)
                b = _e4m3_half(q1, c)
            else:
                a = _row_f16[DT, D](r0, c, False) if ok0 else I32x32(0)
                b = _row_f16[DT, D](r1, c, False) if ok1 else I32x32(0)
            var pr = _vshuff(b, a, Int32(-2))
            _st(
                klhs.unsafe_offset((rb * KB + 2 * c) * CR * 2 + pv),
                pr.slice[32, offset=0](),
            )
            _st(
                klhs.unsafe_offset((rb * KB + 2 * c + 1) * CR * 2 + pv),
                pr.slice[32, offset=32](),
            )


@inline(.never)
def hmx_mm(dst: UPtr, lhs: UPtr, rhs: UPtr, M: Int, K: Int, N: Int):
    """`dst [M, N] = lhs [M, K] . rhs [K, N]` on croutons; matrix thread
    only."""
    var dims = HMXMatmulDims(M, N, K)
    _ = hmx_crouton_matmul_16b(
        dst,
        lhs,
        rhs,
        Pointer(to=dims),
        clear_acc=True,
        write_dst=True,
    )


# ===----------------------------------------------------------------------=== #
# Row max, emit, finish
# ===----------------------------------------------------------------------=== #

comptime _RM_ACC = 4


@inline(.always)
def _rm_lim(st: UPtr, i: Int, k0: Int, BS: Int) -> I16x64:
    """The diagonal's bound: key `k0 + 32 kb + 2 j + par` counts below
    column c's key count when `32 kb + 2 j` is below lane `2 c + par`."""
    var nk = _ld(_gvec(st, i, G_NK))
    var d = vmin(vmax(nk - Int32(k0), I32x32(0)), I32x32(BS + 1))
    var d16 = d.cast[DType.int16]()
    var par = iota[DType.int16, 64]() & 1
    return d16.interleave(d16) - par


@inline(.always)
def _rm_swap(v: F16x64) -> F16x64:
    """Each lane pair's two halfwords swapped: key parity `par` onto
    `1 - par`."""
    var w = bitcast[DType.uint32, 32](v)
    return bitcast[DType.float16, 64]((w >> 16) | (w << 16))


@inline(.always)
def _hmax_f16(a: F16x64, b: F16x64) -> F16x64:
    """The bare `vmax.hf`: LLVM lowers fp16 `max` (`maxnum`) with a NaN
    test and select per operand. It handles no NaN, so the scores are taken
    as finite."""
    return bitcast[DType.float16, 64](
        llvm_intrinsic[
            "llvm.hexagon.V6.vmax.hf.128B", I32x32, has_side_effect=False
        ](bitcast[DType.int32, 32](a), bitcast[DType.int32, 32](b))
    )


@inline(.always)
def _rm_crouton[
    MASK: Bool
](
    cr: Pointer[Float16, MutUnsafeAnyOrigin],
    t0: Int,
    lim: I16x64,
    mut acc: StaticTuple[F16x64, _RM_ACC],
):
    """`_rm_f16` over one crouton, its first key pair `t0`."""
    comptime for j in range(16):
        var v = cr.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](j * 64)
        comptime if MASK:
            var ok = I16x64(Int16(t0 + 2 * j)).lt(lim)
            v = ok.select(v, Float16.min)
        comptime a = j % _RM_ACC
        acc[a] = _hmax_f16(acc[a], v)


@inline(.always)
def _rm_f16[
    BS: Int, G: Int, MASK: Bool
](sp: UPtr, g: Int, lim: I16x64) -> F16x64:
    """`max` over the block's keys of group g's columns, lane-pair
    interleaved, from -inf; masked keys count as -inf."""
    comptime RBK = BS // 32
    var acc = StaticTuple[F16x64, _RM_ACC](fill=F16x64(Float16.min))
    var hp = sp.unsafe_bitcast[Float16]()
    # A runtime loop: unrolled whole, the scheduler hoists every load and
    # spills.
    for kb in range(RBK):
        _rm_crouton[MASK](
            hp.unsafe_offset((kb * G + g) * CR), 32 * kb, lim, acc
        )
    var mx = acc[0]
    comptime for a in range(1, _RM_ACC):
        mx = _hmax_f16(mx, acc[a])
    return _hmax_f16(mx, _rm_swap(mx))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def row_max[
    N: Int, BS: Int
](st: UPtr, s: UPtr, blk: Int, lane: Int, lanes: Int):
    """Per owned group, each column's max over the block's keys below its
    key count, as fp32 (unscaled); no key counts as -inf."""
    comptime G = N // 32
    var hd = _hdr(st)
    var k0 = blk * BS
    var i = 0
    for g in range(lane, G, lanes):
        var kmax = Int(hd.unsafe_offset(W_KMAX + i)[])
        var mx = F16x64(Float16.min)
        if k0 < kmax:
            if k0 + BS <= Int(hd.unsafe_offset(W_KMIN + i)[]):
                mx = _rm_f16[BS, G, False](s, g, I16x64(0))
            else:
                mx = _rm_f16[BS, G, True](s, g, _rm_lim(st, i, k0, BS))
        var m = _f16_to_f32(mx.deinterleave()[0])
        _gvec(st, i, G_MX).unsafe_bitcast[Float32]().unsafe_store[
            alignment=128
        ](m)
        i += 1


@inline(.always)
def _block_score(mx: F32x32, blk: Int, init: Int, ls: I32x32) -> F32x32:
    """A block's unscaled scores as every mode ranks them: the max, then
    init, then local forcing (local wins where both hold). `_scaled`
    applies the scale on the way out: the max is an f16, so a positive
    scale keeps distinct maxima distinct and the ranking is unchanged."""
    var cur = mx
    if blk < init:
        cur = F32x32(FORCE_INIT)
    return I32x32(Int32(blk)).ge(ls).select(F32x32(FORCE_LOCAL), cur)


@inline(.always)
def _scaled(x: Float32, scale: Float32) -> Float32:
    """A ranked score as stored. Scalar, so the product rounds as IEEE."""
    return x if x >= FORCE_LOCAL else x * scale


@inline(.always)
def _vror(v: I32x32, nbytes: Int) -> I32x32:
    """`vror(Vu, Rt)`: byte `nbytes` of `v` to lane 0."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vror.128B", I32x32, has_side_effect=False
    ](v, Int32(nbytes))


@inline(.always)
def _hor(v: I32x32) -> I32x32:
    var x = v
    comptime for s in range(5):
        x = x | _vror(x, 64 >> s)
    return x


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def emit[
    H: Int, N: Int, MODE: Int
](
    st: UPtr,
    score: F32Ptr,
    blk: Int,
    scale: Float32,
    init: Int,
    topk: Int,
    total_q: Int,
    mnb: Int,
    lane: Int,
    lanes: Int,
):
    """The block's scores: written to the score rows (`MODE_SCORE`), or
    inserted into each row's top-k. Single scores leave the vectors through
    a stack vector, and only live rows are visited."""
    var hd = _hdr(st)
    var i = 0
    var t0 = Int(hd.unsafe_offset(W_I0)[]) + Int(hd.unsafe_offset(W_U0)[])
    var stg = stack_allocation[64, Int32, alignment=128]()
    var lanebit = I32x32(1) << iota[DType.int32, 32]()
    for g in range(lane, N // 32, lanes):
        if Int(hd.unsafe_offset(W_KMAX + i)[]) == 0:
            i += 1
            continue
        var mx = (
            _gvec(st, i, G_MX)
            .unsafe_bitcast[Float32]()
            .unsafe_load[width=32, alignment=128]()
        )
        var ls = _ld(_gvec(st, i, G_LS))
        var we = _ld(_gvec(st, i, G_WE))
        var cur = _block_score(mx, blk, init, ls)
        var live = I32x32(Int32(blk)).lt(we)
        comptime if MODE == MODE_SCORE:
            stg.unsafe_store[alignment=128](bitcast[DType.int32, 32](cur))
            (stg.unsafe_offset(32)).unsafe_store[alignment=128](
                _hor(live.select(lanebit, I32x32(0)))
            )
            var ub = bitcast[DType.uint32](
                (stg.unsafe_offset(32)).unsafe_load[volatile=True]()
            )
            while ub != 0:
                var c = Int(count_trailing_zeros(ub))
                ub &= ub - 1
                var col = g * 32 + c
                var t = t0 + col // H
                var h = col % H
                score.unsafe_offset((h * total_q + t) * mnb + blk)[] = _scaled(
                    bitcast[DType.float32](
                        (stg.unsafe_offset(c)).unsafe_load[volatile=True]()
                    ),
                    scale,
                )
        else:
            var tvp = _gvec(st, i, G_TV).unsafe_bitcast[Float32]()
            var tip = _gvec(st, i, G_TI).unsafe_bitcast[Int32]()
            var thr = tvp.unsafe_load[width=32, alignment=128]((topk - 1) * 32)
            var ins = live & cur.gt(thr)
            if ins.reduce_or():
                var bv = I32x32(Int32(blk))
                var prev_v = F32x32(0)
                var prev_i = I32x32(0)
                var prev_g = SIMD[DType.bool, 32](fill=False)
                comptime for j in range(REG_TOPK):
                    var tv = tvp.unsafe_load[width=32, alignment=128](j * 32)
                    var ti = tip.unsafe_load[width=32, alignment=128](j * 32)
                    var gt = ins & cur.gt(tv)
                    var nv = gt.select(cur, tv)
                    var ni = gt.select(bv, ti)
                    comptime if j > 0:
                        nv = prev_g.select(prev_v, nv)
                        ni = prev_g.select(prev_i, ni)
                    tvp.unsafe_store[alignment=128](j * 32, nv)
                    tip.unsafe_store[alignment=128](j * 32, ni)
                    prev_v = tv
                    prev_i = ti
                    prev_g = gt
        i += 1


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def finish[
    H: Int, N: Int, MODE: Int
](
    st: UPtr,
    score: F32Ptr,
    dst: I32Ptr,
    scale: Float32,
    topk: Int,
    total_q: Int,
    mnb: Int,
    nch: Int,
    lane: Int,
    lanes: Int,
):
    """Each live row's top-k: its indices (`MODE_DIRECT`), or its
    candidates into its score row, scores at `z * topk + j` and indices (as
    int32 bits) at `nch * topk + z * topk + j`. Each group's top-k vectors
    are first copied to the stack, so single words are read from there
    rather than from VTCM."""
    var hd = _hdr(st)
    var t0 = Int(hd.unsafe_offset(W_I0)[]) + Int(hd.unsafe_offset(W_U0)[])
    var ncols = Int(hd.unsafe_offset(W_NQ)[]) * H
    var z = Int(hd.unsafe_offset(W_Z)[])
    var stg = stack_allocation[2 * REG_TOPK * 32, Int32, alignment=128]()
    var i = 0
    for g in range(lane, N // 32, lanes):
        # A group past the unit's rows has nothing to write.
        if g * 32 >= ncols:
            break
        var tv = _gvec(st, i, G_TV).unsafe_bitcast[Int32]()
        var ti = _gvec(st, i, G_TI).unsafe_bitcast[Int32]()
        for j in range(topk):
            (stg.unsafe_offset(j * 32)).unsafe_store[alignment=128](
                ti.unsafe_load[width=32, alignment=128](j * 32)
            )
            comptime if MODE != MODE_DIRECT:
                (stg.unsafe_offset((REG_TOPK + j) * 32)).unsafe_store[
                    alignment=128
                ](tv.unsafe_load[width=32, alignment=128](j * 32))
        for c in range(min(32, ncols - g * 32)):
            var col = g * 32 + c
            var t = t0 + col // H
            var h = col % H
            var row = h * total_q + t
            comptime if MODE == MODE_DIRECT:
                for j in range(topk):
                    dst.unsafe_offset(row * topk + j)[] = (
                        stg.unsafe_offset(j * 32 + c)
                    ).unsafe_load[volatile=True]()
            else:
                var sr = score.unsafe_offset(row * mnb)
                for j in range(topk):
                    var v = (
                        stg.unsafe_offset((REG_TOPK + j) * 32 + c)
                    ).unsafe_load[volatile=True]()
                    sr.unsafe_offset(z * topk + j)[] = _scaled(
                        bitcast[DType.float32](v), scale
                    )
                    sr.unsafe_offset((nch + z) * topk + j)[] = bitcast[
                        DType.float32
                    ](
                        (stg.unsafe_offset(j * 32 + c)).unsafe_load[
                            volatile=True
                        ]()
                    )
        i += 1


# ===----------------------------------------------------------------------=== #
# Select: a row's top-k from its scores or from its chunks' candidates
# ===----------------------------------------------------------------------=== #

comptime SEL_TOPK = 0
"""The top-k of a score row's first `ceil(num_keys / BS)` blocks."""
comptime SEL_MERGE = 1
"""The top-k of the `nch * topk` candidates `MODE_PARTIAL` left in the row,
in (chunk, rank) order; an index of -1 or a score of -inf is padding."""

comptime SEL_GONE = Int32.min
"""The key of a candidate that is padding, already taken, or never
selectable (NaN or -inf)."""

comptime _KEY_NEG_INF = Int32.min + 0x7FFFFF
comptime _KEY_POS_INF = Int32(0x7F800000)

comptime _SEL_SLACK = 32
"""Candidates past `topk` (rounded up to a vector) that the bisection may
keep; ranking costs grow with the square of the candidates kept."""
comptime _SEL_VOUT = 4
"""The most (output vector, kept vector) pairs for which the select
writes its output as whole vectors rather than word by word."""


def msa_sel_bytes(MAXC: Int) -> Int:
    """A select row's VTCM: the keys and (merge) the indices, then the
    kept candidates' keys, positions, (merge) indices and ranks."""
    return MAXC * 24


@inline(.always)
def _rank_key(bits: I32x32) -> I32x32:
    """fp32 bits as an int32 ordered as the values are, -0 as +0, so ties
    compare equal exactly as the fp32 compare has them. NaN and -inf are
    `SEL_GONE`: the parent's selection never picks them (nothing beats its
    -inf sentinel), nor does the fused top-k's strict insertion."""
    var k = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    k = bits.eq(I32x32(Int32.min)).select(I32x32(0), k)
    var live = k.gt(I32x32(_KEY_NEG_INF)) & k.le(I32x32(_KEY_POS_INF))
    return live.select(k, I32x32(SEL_GONE))


@inline(.always)
def _valign(hi: I32x32, lo: I32x32, nbytes: Int) -> I32x32:
    """`valign(Vu, Vv, Rt)`: bytes `[nbytes, nbytes + 128)` of `hi:lo`."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.valignb.128B", I32x32, has_side_effect=False
    ](hi, lo, Int32(nbytes))


@inline(.always)
def _hsum(v: I32x32) -> I32x32:
    """Every lane: the sum of `v`'s lanes."""
    var x = v
    comptime for s in range(5):
        x = x + _vror(x, 64 >> s)
    return x


@inline(.always)
def _hmax(v: I32x32) -> I32x32:
    var x = v
    comptime for s in range(5):
        x = vmax(x, _vror(x, 64 >> s))
    return x


@inline(.always)
def _hmin(v: I32x32) -> I32x32:
    var x = v
    comptime for s in range(5):
        x = vmin(x, _vror(x, 64 >> s))
    return x


@inline(.always)
def _word0(v: I32x32, stg: Pointer[Int32, MutUnsafeUntrackedOrigin]) -> Int:
    """Lane 0 of `v` through a stack word: volatile, so the compiler keeps
    the store and load rather than a vector-to-scalar move."""
    stg.unsafe_store[alignment=128](v)
    return Int(stg.unsafe_load[volatile=True]())


@inline(.always)
def _row_vec(sr: I32Ptr, start: Int, end: Int) -> I32x32:
    """Words `[start, start + 32)` of `sr`, of which only those before
    `end` are read: the aligned lines holding `start` and `end - 1`, joined.
    A line holding a word of the row is inside the row's mapping."""
    if end - start >= 32:
        return sr.unsafe_load[width=32, alignment=4](start)
    var a = Int(sr) + 4 * start
    var lo = I32Ptr(unsafe_from_address=a & ~127)
    var hi = I32Ptr(unsafe_from_address=(Int(sr) + 4 * end - 4) & ~127)
    return _valign(
        hi.unsafe_load[width=32, alignment=128](),
        lo.unsafe_load[width=32, alignment=128](),
        a & 127,
    )


@inline(.always)
def _l2fetch_words(p: I32Ptr, n: Int):
    """Starts `p[0, n)` into L2, as boxes of at most 255 lines."""
    var a = Int(p) & ~127
    var lines = (Int(p) + 4 * n - a + 127) // 128
    while lines > 0:
        var h = min(lines, 255)
        llvm_intrinsic[
            "llvm.hexagon.Y4.l2fetch", NoneType, has_side_effect=True
        ](I32Ptr(unsafe_from_address=a), UInt32((128 << 16) | (128 << 8) | h))
        a += 128 * h
        lines -= h


@inline(.always)
def _bit_transpose(x: I32x32) -> I32x32:
    """The 32 x 32 bit matrix of `x` (lane l, bit j) transposed: bit l of
    lane j of the result is bit j of lane l of `x`. Each step swaps the
    off-diagonal blocks of size b between lanes l and l + b."""
    var lanes = iota[DType.int32, 32]()
    var y = x
    comptime for s in range(5):
        comptime b = 16 >> s
        # The bits j with j & b set: 0xFFFF0000, 0xFF00FF00, ... 0xAAAAAAAA.
        comptime hi_bits = Int32(
            -65536 if b
            == 16 else (
                -16711936 if b
                == 8 else (
                    -252645136 if b
                    == 4 else (-858993460 if b == 2 else -1431655766)
                )
            )
        )
        var mh = I32x32(hi_bits)
        var down = _vror(y, 4 * b)
        var up = _vror(y, 128 - 4 * b)
        var lo_lane = (lanes & Int32(b)).eq(I32x32(0))
        var as_lo = (y & ~mh) | ((down << Int32(b)) & mh)
        var as_hi = (y & mh) | ((up >> Int32(b)) & ~mh)
        y = lo_lane.select(as_lo, as_hi)
    return y


@inline(.always)
def _vgather(dst: I32Ptr, base: I32Ptr, words: Int, idx: I32x32):
    """`dst[l] = base[idx[l]]` for `idx[l] < words`, by one vector gather;
    all three in VTCM."""
    llvm_intrinsic[
        "llvm.hexagon.V6.vgathermw.128B", NoneType, has_side_effect=True
    ](dst, Int32(Int(base)), Int32(4 * words - 1), idx << 2)


@inline(.always)
def _sel_gather[
    M: Bool
](
    pos: I32x32,
    at: Int,
    kp: I32Ptr,
    ip: I32Ptr,
    sk: I32Ptr,
    sp: I32Ptr,
    so: I32Ptr,
    words: Int,
):
    """A vector of kept candidates at `at`: positions `pos`, their keys
    and (merge) indices."""
    sp.unsafe_store[alignment=128](at, pos)
    _vgather(sk.unsafe_offset(at), kp, words, pos)
    comptime if M:
        _vgather(so.unsafe_offset(at), ip, words, pos)


@inline(.always)
def _sel_in(x: I32x32, p: I32x32, a: Int, pb: Int) -> SIMD[DType.bool, 32]:
    """Candidates ranked above `(a, pb)`: a key above `a`, or a key of `a`
    at a position before `pb`."""
    return x.gt(I32x32(Int32(a))) | (
        x.eq(I32x32(Int32(a))) & p.lt(I32x32(Int32(pb)))
    )


@inline(.always)
def _sel_count(
    kp: I32Ptr,
    nv4: Int,
    a: Int,
    pb: Int,
    stg: Pointer[Int32, MutUnsafeUntrackedOrigin],
) -> Int:
    """The keys of `kp[0, 32 nv4)` ranked above `(a, pb)` (`_sel_in`),
    four vectors a step; `nv4` is a multiple of four."""
    var lanes = iota[DType.int32, 32]()
    var c = Array[I32x32, 4](fill=I32x32(0))
    var av = I32x32(Int32(a))
    if pb == 0:
        for v in range(0, nv4, 4):
            comptime for q in range(4):
                var x = kp.unsafe_load[width=32, alignment=128]((v + q) * 32)
                c[q] += x.gt(av).select(I32x32(1), I32x32(0))
    else:
        for v in range(0, nv4, 4):
            comptime for q in range(4):
                var x = kp.unsafe_load[width=32, alignment=128]((v + q) * 32)
                var p = lanes + Int32((v + q) * 32)
                c[q] += _sel_in(x, p, a, pb).select(I32x32(1), I32x32(0))
    return _word0(_hsum((c[0] + c[1]) + (c[2] + c[3])), stg)


@inline(.always)
def _key_vec[M: Bool](bits: I32x32, ix: I32x32) -> I32x32:
    """A vector of candidates' keys: `_rank_key`, and (merge) `SEL_GONE`
    where the index is -1."""
    var k = _rank_key(bits)
    comptime if M:
        k = ix.eq(I32x32(-1)).select(I32x32(SEL_GONE), k)
    return k


@inline(.always)
def _sel_out(
    rk: I32Ptr,
    ov: I32Ptr,
    dst: I32Ptr,
    mv: Int,
    topk: Int,
    stg: Pointer[Int32, MutUnsafeUntrackedOrigin],
):
    """`dst[rk[i]] = ov[i]` for every rank under `topk`, then -1."""
    var done = 0
    for ia in range(mv):
        (stg.unsafe_offset(480)).unsafe_store[alignment=128](
            rk.unsafe_load[width=32, alignment=128](ia * 32)
        )
        (stg.unsafe_offset(512)).unsafe_store[alignment=128](
            ov.unsafe_load[width=32, alignment=128](ia * 32)
        )
        for l in range(32):
            var r = Int(
                (stg.unsafe_offset(480 + l)).unsafe_load[volatile=True]()
            )
            if r < topk:
                dst.unsafe_offset(r)[] = (
                    stg.unsafe_offset(512 + l)
                ).unsafe_load[volatile=True]()
                done += 1
    for j in range(done, topk):
        dst.unsafe_offset(j)[] = -1


@inline(.always)
def _sel_rank_rows(ks: I32Ptr, rk: I32Ptr, mv: Int, first: Int, step: Int):
    """`rk[32 ia, 32 ia + 32)`: each candidate's output slot, for the vectors
    `ia = first, first + step, ...` of the `mv` vectors of kept keys `ks`.
    Candidates sit in position order, so one of an earlier vector precedes on
    an equal key, and within a vector the rotation says. A candidate's rank is
    its output slot; one never selectable (or padding) gets none, and the
    live ones fill slots from 0."""
    var lanes = iota[DType.int32, 32]()
    for ia in range(first, mv, step):
        var ka = ks.unsafe_load[width=32, alignment=128](ia * 32)
        var acc0 = I32x32(0)
        var acc1 = I32x32(0)
        for ib in range(mv):
            var kb = ks.unsafe_load[width=32, alignment=128](ib * 32)
            if ib < ia:
                comptime for r in range(0, 32, 2):
                    acc0 += ka.gt(_vror(kb, 4 * r)).select(I32x32(0), I32x32(1))
                    acc1 += ka.gt(_vror(kb, 4 * r + 4)).select(
                        I32x32(0), I32x32(1)
                    )
            elif ib > ia:
                comptime for r in range(0, 32, 2):
                    acc0 += _vror(kb, 4 * r).gt(ka).select(I32x32(1), I32x32(0))
                    acc1 += (
                        _vror(kb, 4 * r + 4).gt(ka).select(I32x32(1), I32x32(0))
                    )
            else:
                comptime for r in range(1, 32):
                    var kr = _vror(kb, 4 * r)
                    var before = lanes.ge(I32x32(32 - r))
                    var hit = (kr.gt(ka) | (kr.eq(ka) & before)).select(
                        I32x32(1), I32x32(0)
                    )
                    comptime if r % 2 == 0:
                        acc0 += hit
                    else:
                        acc1 += hit
        rk.unsafe_store[alignment=128](
            ia * 32,
            ka.ne(I32x32(SEL_GONE)).select(acc0 + acc1, I32x32(Int32.max)),
        )


@inline(.always)
def _sel_emit(
    rk: I32Ptr,
    ov: I32Ptr,
    dst: I32Ptr,
    mv: Int,
    topk: Int,
    stg: Pointer[Int32, MutUnsafeUntrackedOrigin],
):
    """`dst[0, topk)` from the ranks in `rk` and the candidates `ov`."""
    var lanes = iota[DType.int32, 32]()
    var nov = topk // 32
    if topk % 32 == 0 and Int(dst) & 127 == 0 and nov * mv <= _SEL_VOUT:
        # Each output vector by matching ranks under every rotation.
        for o in range(nov):
            var want = lanes + Int32(o * 32)
            var out = I32x32(-1)
            for ib in range(mv):
                var rb = rk.unsafe_load[width=32, alignment=128](ib * 32)
                var vb = ov.unsafe_load[width=32, alignment=128](ib * 32)
                comptime for r in range(32):
                    out = (
                        _vror(rb, 4 * r).eq(want).select(_vror(vb, 4 * r), out)
                    )
            dst.unsafe_store[alignment=128](o * 32, out)
    else:
        _sel_out(rk, ov, dst, mv, topk, stg)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def select_rank_row(ks: I32Ptr, rk: I32Ptr, mv: Int, ia: Int):
    """`rk[32 ia, 32 ia + 32)` of `select_row`'s ranking: the one vector `ia`
    of the `mv` vectors of kept keys `ks`. Vectors are independent, so any
    core can take one; `ia` past the last does nothing."""
    _sel_rank_rows(ks, rk, mv, ia, mv)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def select_finish[
    MODE: Int, MAXC: Int
](buf: UPtr, dst: I32Ptr, state: Int, topk: Int):
    """The output of a `select_row[PREP=True]` whose `buf` now holds every
    vector's ranks (`select_rank_row`): `state` is that call's result."""
    comptime M = MODE == SEL_MERGE
    var kp = buf.unsafe_bitcast[Int32]()
    var ip = kp.unsafe_offset(MAXC)
    var sp = kp.unsafe_offset(3 * MAXC)
    var so = kp.unsafe_offset(4 * MAXC)
    var stg = stack_allocation[17 * 32, Int32, alignment=128]()
    var ov = sp
    comptime if M:
        ov = so if state & 1 != 0 else ip
    _sel_emit(so.unsafe_offset(MAXC), ov, dst, state >> 1, topk, stg)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def select_row[
    MODE: Int, MAXC: Int, PREP: Bool = False
](buf: UPtr, sr: I32Ptr, dst: I32Ptr, n: Int, topk: Int) -> Int:
    """`dst[0, topk)`: the `n` candidates of score row `sr` ranked by value
    descending, ties to the earlier candidate, then -1.

    The keys go to VTCM; a bisection on (key, position) finds a bound that
    at least `topk` and at most `topk + _SEL_SLACK` (rounded up to a
    vector) candidates rank above, or exactly `topk` when keys tie there.
    Those candidates are gathered in position order, and each one's rank
    among them is how many precede it: a greater key, or an equal key
    earlier. A row of at most that many candidates skips the bisection and
    ranks them all. VTCM is touched by vectors only; single words move
    through stack vectors. Loops run four independent vectors a step.

    With `PREP` it stops before the ranking and returns `2 * vectors + 1` if it
    gathered the kept candidates (`vectors` of kept keys follow in `buf`, at
    `kp` or, gathered, at `sk`), else `2 * vectors`; the ranks and output are
    then `select_rank_row` and `select_finish`. Otherwise it returns 0."""
    comptime M = MODE == SEL_MERGE
    comptime assert MAXC % 128 == 0, "whole steps of four vectors"
    var nv = (n + 31) // 32
    var nv4 = (nv + 3) // 4 * 4
    var kp = buf.unsafe_bitcast[Int32]()
    var ip = kp.unsafe_offset(MAXC)
    var sk = ip.unsafe_offset(MAXC)
    var sp = sk.unsafe_offset(MAXC)
    var so = sp.unsafe_offset(MAXC)
    # Stack vectors: 0-3 lane words, 4-7 keys, 8-11 (merge) indices, 12-14
    # the kept candidates' keys, positions and (merge) indices until a
    # vector of them fills, 15-16 a vector's ranks and outputs.
    var stg = stack_allocation[17 * 32, Int32, alignment=128]()
    var lanes = iota[DType.int32, 32]()
    _l2fetch_words(sr, 2 * n if M else n)
    var cnt = Array[I32x32, 4](fill=I32x32(0))
    var mx = Array[I32x32, 4](fill=I32x32(SEL_GONE))
    var mn = Array[I32x32, 4](fill=I32x32(Int32.max))
    var nf4 = n // 128 * 4
    for v in range(0, nf4, 4):
        var bits = Array[I32x32, 4](uninitialized=True)
        var ixs = Array[I32x32, 4](fill=I32x32(0))
        comptime for q in range(4):
            bits[q] = sr.unsafe_load[width=32, alignment=4]((v + q) * 32)
            comptime if M:
                ixs[q] = sr.unsafe_load[width=32, alignment=4](n + (v + q) * 32)
        comptime for q in range(4):
            var k = _key_vec[M](bits[q], ixs[q])
            comptime if M:
                ip.unsafe_store[alignment=128]((v + q) * 32, ixs[q])
            kp.unsafe_store[alignment=128]((v + q) * 32, k)
            var live = k.ne(I32x32(SEL_GONE))
            cnt[q] += live.select(I32x32(1), I32x32(0))
            mx[q] = vmax(mx[q], k)
            mn[q] = vmin(mn[q], live.select(k, I32x32(Int32.max)))
    for v in range(nf4, nv4):
        var tail = lanes.lt(I32x32(Int32(n - v * 32)))
        var bits = I32x32(-8388608)
        var ix = I32x32(-1)
        if v < nv:
            bits = tail.select(_row_vec(sr, v * 32, n), bits)
            comptime if M:
                ix = tail.select(_row_vec(sr, n + v * 32, 2 * n), ix)
        var k = _key_vec[M](bits, ix)
        comptime if M:
            ip.unsafe_store[alignment=128](v * 32, ix)
        kp.unsafe_store[alignment=128](v * 32, k)
        var live = k.ne(I32x32(SEL_GONE))
        cnt[0] += live.select(I32x32(1), I32x32(0))
        mx[0] = vmax(mx[0], k)
        mn[0] = vmin(mn[0], live.select(k, I32x32(Int32.max)))
    var cap = ((topk + 31) // 32) * 32 + _SEL_SLACK
    var ks = kp
    var ov = sp
    var ms: Int
    var gathered = False
    if nv * 32 <= cap:
        comptime if M:
            ov = ip
        else:
            for v in range(nv):
                sp.unsafe_store[alignment=128](v * 32, lanes + Int32(v * 32))
        ms = nv * 32
    else:
        var c_all = _word0(_hsum((cnt[0] + cnt[1]) + (cnt[2] + cnt[3])), stg)
        # f(a) = #keys > a. Invariant f(lo) >= topk > f(hi), unless every
        # live key is in (then f(lo) = c_all <= cap and the loop is done).
        var lo = (
            _word0(_hmin(vmin(vmin(mn[0], mn[1]), vmin(mn[2], mn[3]))), stg) - 1
        )
        var hi = _word0(
            _hmax(vmax(vmax(mx[0], mx[1]), vmax(mx[2], mx[3]))), stg
        )
        var flo = c_all
        while flo > cap and lo + 1 < hi:
            var mid = (lo >> 1) + (hi >> 1) + (lo & hi & 1)
            var f = _sel_count(kp, nv4, mid, 0, stg)
            if f >= topk:
                lo = mid
                flo = f
            else:
                hi = mid
        var a = lo
        var pb = 0
        if flo > cap:
            # More than `cap` keys tie at `hi`: keep the earliest of them,
            # so exactly `topk` rank above (hi, pb).
            a = hi
            var plo = 0
            var phi = nv * 32
            while plo + 1 < phi:
                var pm = (plo + phi) // 2
                if _sel_count(kp, nv4, hi, pm, stg) >= topk:
                    phi = pm
                else:
                    plo = pm
            pb = phi
        # Positions in order through a stack vector; each full vector of
        # them gathers its keys (and indices) from VTCM.
        var c = 0
        for blk in range(0, nv4, 32):
            var nb = min(32, nv4 - blk)
            var w = I32x32(0)
            for j in range(nb):
                var v = blk + j
                var x = kp.unsafe_load[width=32, alignment=128](v * 32)
                w = w | _sel_in(x, lanes + Int32(v * 32), a, pb).select(
                    I32x32(Int32(1) << Int32(j)), I32x32(0)
                )
            stg.unsafe_store[alignment=128](_bit_transpose(w))
            for j in range(nb):
                var ub = bitcast[DType.uint32](
                    (stg.unsafe_offset(j)).unsafe_load[volatile=True]()
                )
                var p0 = (blk + j) * 32
                while ub != 0:
                    var l = Int(count_trailing_zeros(ub))
                    ub &= ub - 1
                    stg.unsafe_offset(416 + (c & 31))[] = Int32(p0 + l)
                    c += 1
                    if c & 31 == 0:
                        _sel_gather[M](
                            (stg.unsafe_offset(416)).unsafe_load[
                                width=32, alignment=128
                            ](),
                            c - 32,
                            kp,
                            ip,
                            sk,
                            sp,
                            so,
                            MAXC,
                        )
        ms = ((c + 31) // 32) * 32
        if c & 31 != 0:
            # Lanes past the last candidate gather nothing and stay padding.
            var fill = lanes.lt(I32x32(Int32(c & 31)))
            sk.unsafe_store[alignment=128](ms - 32, I32x32(SEL_GONE))
            _sel_gather[M](
                fill.select(
                    (stg.unsafe_offset(416)).unsafe_load[
                        width=32, alignment=128
                    ](),
                    I32x32(Int32(MAXC)),
                ),
                ms - 32,
                kp,
                ip,
                sk,
                sp,
                so,
                MAXC,
            )
        ks = sk
        gathered = True
        comptime if M:
            ov = so
    var mv = ms // 32
    var rk = so.unsafe_offset(MAXC)
    comptime if PREP:
        return mv * 2 + (1 if gathered else 0)
    _sel_rank_rows(ks, rk, mv, 0, 1)
    _sel_emit(rk, ov, dst, mv, topk, stg)
    return 0


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def select_row_positional[
    MAXC: Int
](buf: UPtr, sr: I32Ptr, dst: I32Ptr, n: Int, topk: Int):
    """`dst[0, topk)`: the positions of the `topk` greatest of the `n`
    candidates of score row `sr` (in VTCM, `n <= MAXC`), in position order
    and then -1; ties go to the earlier candidate, the rule of `select_row`."""
    comptime assert MAXC % 128 == 0, "whole steps of four vectors"
    var nv = (n + 31) // 32
    var nv4 = (nv + 3) // 4 * 4
    var kp = buf.unsafe_bitcast[Int32]()
    var stg = stack_allocation[2 * 32, Int32, alignment=128]()
    var lanes = iota[DType.int32, 32]()
    var cnt = Array[I32x32, 4](fill=I32x32(0))
    var mx = Array[I32x32, 4](fill=I32x32(SEL_GONE))
    var mn = Array[I32x32, 4](fill=I32x32(Int32.max))
    var nf4 = n // 128 * 4
    for v in range(0, nf4, 4):
        var bits = Array[I32x32, 4](uninitialized=True)
        comptime for q in range(4):
            bits[q] = sr.unsafe_load[width=32, alignment=4]((v + q) * 32)
        comptime for q in range(4):
            var k = _rank_key(bits[q])
            kp.unsafe_store[alignment=128]((v + q) * 32, k)
            var live = k.ne(I32x32(SEL_GONE))
            cnt[q] += live.select(I32x32(1), I32x32(0))
            mx[q] = vmax(mx[q], k)
            mn[q] = vmin(mn[q], live.select(k, I32x32(Int32.max)))
    for v in range(nf4, nv4):
        var tail = lanes.lt(I32x32(Int32(n - v * 32)))
        var bits = I32x32(-8388608)
        if v < nv:
            bits = tail.select(_row_vec(sr, v * 32, n), bits)
        var k = _rank_key(bits)
        kp.unsafe_store[alignment=128](v * 32, k)
        var live = k.ne(I32x32(SEL_GONE))
        cnt[0] += live.select(I32x32(1), I32x32(0))
        mx[0] = vmax(mx[0], k)
        mn[0] = vmin(mn[0], live.select(k, I32x32(Int32.max)))
    var c_all = _word0(_hsum((cnt[0] + cnt[1]) + (cnt[2] + cnt[3])), stg)
    var lo = (
        _word0(_hmin(vmin(vmin(mn[0], mn[1]), vmin(mn[2], mn[3]))), stg) - 1
    )
    var a = lo
    var pb = 0
    if c_all > topk:
        # f(a) = #keys > a. Invariant f(lo) >= topk > f(hi); at the end
        # lo + 1 == hi, so the keys equal to `hi` (at least one) are the
        # ties, of which the earliest `topk - f(hi)` are taken.
        var hi = _word0(
            _hmax(vmax(vmax(mx[0], mx[1]), vmax(mx[2], mx[3]))), stg
        )
        while lo + 1 < hi:
            var mid = (lo >> 1) + (hi >> 1) + (lo & hi & 1)
            if _sel_count(kp, nv4, mid, 0, stg) >= topk:
                lo = mid
            else:
                hi = mid
        a = hi
        var plo = 0
        var phi = nv * 32
        while plo + 1 < phi:
            var pm = (plo + phi) // 2
            if _sel_count(kp, nv4, hi, pm, stg) >= topk:
                phi = pm
            else:
                plo = pm
        pb = phi
    # Positions in order: a block of 32 vectors' membership masks, bit-
    # transposed so that lane j holds vector j's 32 lane bits.
    var c = 0
    for blk in range(0, nv4, 32):
        var nb = min(32, nv4 - blk)
        var w = I32x32(0)
        for j in range(nb):
            var v = blk + j
            var x = kp.unsafe_load[width=32, alignment=128](v * 32)
            w = w | _sel_in(x, lanes + Int32(v * 32), a, pb).select(
                I32x32(Int32(1) << Int32(j)), I32x32(0)
            )
        stg.unsafe_store[alignment=128](_bit_transpose(w))
        for j in range(nb):
            var ub = bitcast[DType.uint32](
                (stg.unsafe_offset(j)).unsafe_load[volatile=True]()
            )
            var p0 = (blk + j) * 32
            while ub != 0:
                var l = Int(count_trailing_zeros(ub))
                ub &= ub - 1
                if c < topk:
                    dst.unsafe_offset(c)[] = Int32(p0 + l)
                c += 1
    for j in range(c, topk):
        dst.unsafe_offset(j)[] = -1


@inline(.always)
def _ddr_word(p: I32Ptr, i: Int) -> Int:
    """`p[i]` by a vector load of its aligned line and a vector-to-scalar
    move, instead of a scalar load from device memory."""
    var a = Int(p) + 4 * i
    var line = I32Ptr(unsafe_from_address=a & ~127)
    return Int(
        llvm_intrinsic[
            "llvm.hexagon.V6.extractw.128B", Int32, has_side_effect=False
        ](line.unsafe_load[width=32, alignment=128](), Int32(a & 127))
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
@__allow_legacy_any_origin_fields
def sel_row_blocks[
    BS: Int
](iro: I32Ptr, pre: I32Ptr, batch: Int, t: Int) -> Int:
    """The blocks of query `t`'s score row: its request is the last `b`
    with `iro[b] <= t`."""

    # The last request starting at or before `t`.
    var lo = max(
        bisect_right(
            batch,
            t,
            lambda (b: Int) {iro} -> Int: _ddr_word(iro, b),
        )
        - 1,
        0,
    )
    var nk = _ddr_word(pre, lo) + (t - _ddr_word(iro, lo)) + 1
    return (nk + BS - 1) // BS
