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
"""Muse Spark's Q and K head norms, RoPE and cache store, in one launch.

`qk_norm_rope_store` treats each 64-channel (token, head) row with 8 lanes
of 8 channels (16 bytes) and no shared memory. Of a `[q | k | v | ...]`
projection, it writes `q = rope(rms_norm(q) * q_scale)` to the output and
stores `k = rope(rms_norm(k))` and `v` to the paged cache. RoPE's rotate-half
partner is 4 lanes over.

Every step rounds where the unfused ops round, and the norm adds in their
order (`head_norm`), so the outputs are theirs bit for bit. The schedule and
the arithmetic are the Moka component's
(`Kernels/moka/kernels/moka_norm/head_norm_rope_plan.mojo`), whose ops call
the lane functions below.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import ceildiv, rsqrt
from std.memory import MutOpaquePointer

from algorithm.bisect import bisect_right
from internal_utils.fp8_utils import cast_saturating
from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.primitives import warp

from nn.fused_qk_rope import rope_value

comptime HEAD_DIM = 64
comptime LANES = 8
"""Lanes per head row."""
comptime VEC = HEAD_DIM // LANES
comptime TILE_ROWS = 32
"""Head rows per CTA."""
comptime THREADS = TILE_ROWS * LANES

comptime POISONS = 4
"""Planted faults, `poison` 1 through 4, each of which a test must catch:
1 drops Q's scale, 2 stores K one position late, 3 ropes with the lane's own
half for its partner, 4 skips the last token."""

comptime In[T: DType] = Pointer[Scalar[T], ImmUnsafeUntrackedOrigin]
comptime Out[T: DType] = Pointer[Scalar[T], MutUnsafeUntrackedOrigin]
comptime Piece = SIMD[DType.bfloat16, VEC]


struct QkArgs[
    cache_dtype: DType,
    freq_dtype: DType = DType.float32,
    *,
    qkv_origin: ImmOrigin,
    q_out_origin: MutOrigin,
    freqs_origin: ImmOrigin,
    offsets_origin: ImmOrigin,
    cache_lengths_origin: ImmOrigin,
    lut_origin: ImmOrigin,
    k_rows_origin: MutOrigin,
    v_rows_origin: MutOrigin,
](DevicePassable, ImplicitlyCopyable):
    """`qk_norm_rope_store`'s operands, one kernel parameter. Each operand
    keeps its own origin, so the arguments borrow the buffers they point
    into."""

    var qkv: ImmPointer[BFloat16, Self.qkv_origin]
    """The projection, `qkv_stride` elements a token."""
    var q_out: MutPointer[BFloat16, Self.q_out_origin]
    """The roped Q `[tokens, n_q * HEAD_DIM]`."""
    var freqs: ImmPointer[Scalar[Self.freq_dtype], Self.freqs_origin]
    """Interleaved (cos, sin) pairs `[positions, HEAD_DIM]`."""
    var offsets: ImmPointer[UInt32, Self.offsets_origin]
    """Ragged row offsets `[batch + 1]`."""
    var cache_lengths: ImmPointer[UInt32, Self.cache_lengths_origin]
    var lut: ImmPointer[UInt32, Self.lut_origin]
    """The page table, `lut_cols` pages a sequence."""
    var k_rows: MutPointer[Scalar[Self.cache_dtype], Self.k_rows_origin]
    """This layer's key plane: rows of `n_kv * HEAD_DIM`, `page_rows` rows
    from one page to the next."""
    var v_rows: MutPointer[Scalar[Self.cache_dtype], Self.v_rows_origin]
    var qkv_stride: Int64
    var tokens: Int64
    var batch: Int64
    var lut_cols: Int64
    var page_rows: Int64
    var eps: Float32
    var q_scale: Float32
    """The Q factor, already rounded to bf16."""

    comptime device_type: AnyType = Self

    def __init__(
        out self,
        qkv: ImmPointer[BFloat16, Self.qkv_origin],
        q_out: MutPointer[BFloat16, Self.q_out_origin],
        freqs: ImmPointer[Scalar[Self.freq_dtype], Self.freqs_origin],
        offsets: ImmPointer[UInt32, Self.offsets_origin],
        cache_lengths: ImmPointer[UInt32, Self.cache_lengths_origin],
        lut: ImmPointer[UInt32, Self.lut_origin],
        k_rows: MutPointer[Scalar[Self.cache_dtype], Self.k_rows_origin],
        v_rows: MutPointer[Scalar[Self.cache_dtype], Self.v_rows_origin],
        qkv_stride: Int64,
        tokens: Int64,
        batch: Int64,
        lut_cols: Int64,
        page_rows: Int64,
        eps: Float32,
        q_scale: Float32,
    ) __accesses(
        none Self.qkv_origin,
        none Self.q_out_origin,
        none Self.freqs_origin,
        none Self.offsets_origin,
        none Self.cache_lengths_origin,
        none Self.lut_origin,
        none Self.k_rows_origin,
        none Self.v_rows_origin,
    ):
        """Takes the key and value planes from two caches."""
        self.qkv = qkv
        self.q_out = q_out
        self.freqs = freqs
        self.offsets = offsets
        self.cache_lengths = cache_lengths
        self.lut = lut
        self.k_rows = k_rows
        self.v_rows = v_rows
        self.qkv_stride = qkv_stride
        self.tokens = tokens
        self.batch = batch
        self.lut_cols = lut_cols
        self.page_rows = page_rows
        self.eps = eps
        self.q_scale = q_scale

    def __init__[
        qkv_o: ImmOrigin,
        q_out_o: MutOrigin,
        freqs_o: ImmOrigin,
        offsets_o: ImmOrigin,
        cache_lengths_o: ImmOrigin,
        lut_o: ImmOrigin,
        kv_o: MutOrigin,
    ](
        out self: QkArgs[
            Self.cache_dtype,
            Self.freq_dtype,
            qkv_origin=qkv_o,
            q_out_origin=q_out_o,
            freqs_origin=freqs_o,
            offsets_origin=offsets_o,
            cache_lengths_origin=cache_lengths_o,
            lut_origin=lut_o,
            k_rows_origin=kv_o,
            v_rows_origin=kv_o,
        ],
        qkv: ImmPointer[BFloat16, qkv_o],
        q_out: MutPointer[BFloat16, q_out_o],
        freqs: ImmPointer[Scalar[Self.freq_dtype], freqs_o],
        offsets: ImmPointer[UInt32, offsets_o],
        cache_lengths: ImmPointer[UInt32, cache_lengths_o],
        lut: ImmPointer[UInt32, lut_o],
        kv_rows: MutPointer[Scalar[Self.cache_dtype], kv_o],
        v_offset: Int,
        qkv_stride: Int64,
        tokens: Int64,
        batch: Int64,
        lut_cols: Int64,
        page_rows: Int64,
        eps: Float32,
        q_scale: Float32,
    ) __accesses(
        none qkv_o,
        none q_out_o,
        none freqs_o,
        none offsets_o,
        none cache_lengths_o,
        none lut_o,
        none kv_o,
    ):
        """Borrows the key and value planes from one cache allocation.

        The planes occupy disjoint regions but share the cache's origin.
        `v_offset` is the distance in elements from the start of the key
        plane to the start of the value plane.
        """
        self.qkv = qkv
        self.q_out = q_out
        self.freqs = freqs
        self.offsets = offsets
        self.cache_lengths = cache_lengths
        self.lut = lut
        self.k_rows = kv_rows
        self.v_rows = kv_rows.unsafe_offset(v_offset)
        self.qkv_stride = qkv_stride
        self.tokens = tokens
        self.batch = batch
        self.lut_cols = lut_cols
        self.page_rows = page_rows
        self.eps = eps
        self.q_scale = q_scale

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @staticmethod
    @__name(t"qk_norm_rope_store_q{n_q}_kv{n_kv}_p{poison}")
    def kernel[n_q: Int, n_kv: Int, page_size: Int, poison: Int](a: Self):
        """The launch's kernel, over these operands' own origins: a kernel
        takes a concrete type, and this one is the caller's."""
        var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
        # Whole warps fall past the end, so the shuffles see full warps.
        if i < qk_lanes[n_q, n_kv](Int(a.tokens) - Int(poison == 4)):
            qk_lane[n_q, n_kv, page_size, poison](a, i)


@always_inline
def head_norm(x: Piece, eps: Float32) -> Piece:
    """The lane's piece of `rms_norm` over its 8-lane head row.

    Adds as `rowwise`'s warp tier does at 64 channels: a group of 8 lanes per
    row, lane `l` sums its channels `8l .. 8l + 7` with `reduce_add`, then
    `lane_group_sum` joins the group.
    """
    var xf = x.cast[DType.float32]()
    var sq = xf * xf
    var ssq = warp.lane_group_sum[num_lanes=LANES](sq.reduce_add())
    return (xf * rsqrt(ssq / Float32(HEAD_DIM) + eps)).cast[DType.bfloat16]()


@always_inline
def _batch_of(offsets: ImmPointer[UInt32, _], batch: Int, token: Int) -> Int:
    """The sequence holding `token`: the last offset at or below it."""

    return max(
        bisect_right(
            batch,
            token,
            lambda i {offsets}: Int(offsets.unsafe_offset(i)[]),
        )
        - 1,
        0,
    )


@always_inline
def qk_lanes[n_q: Int, n_kv: Int](tokens: Int) -> Int:
    """Lanes over `tokens` tokens: whole warps, since a token's rows are."""
    comptime assert ((n_q + 2 * n_kv) * LANES) % WARP_SIZE == 0
    return tokens * (n_q + 2 * n_kv) * LANES


@always_inline
def qk_lane[
    n_q: Int,
    n_kv: Int,
    page_size: Int,
    poison: Int,
](a: QkArgs, i: Int):
    """Lane `i`'s 8 channels of its (token, head) row. Every lane of a
    token's warps must call it: the norm and RoPE shuffle across them."""
    comptime cache_dtype = type_of(a).cache_dtype
    comptime heads = n_q + 2 * n_kv
    comptime half = HEAD_DIM // 2
    var row = i // LANES
    var d = (i % LANES) * VEC
    var token = row // heads
    var head = row % heads
    var bi = _batch_of(a.offsets, Int(a.batch), token)
    var pos = (
        Int(a.cache_lengths.unsafe_offset(bi)[])
        + token
        - Int(a.offsets.unsafe_offset(bi)[])
    )
    var x = a.qkv.unsafe_offset(
        token * Int(a.qkv_stride) + head * HEAD_DIM + d
    ).unsafe_load[width=VEC, alignment=16]()
    var n = head_norm(x, a.eps)
    comptime if poison != 1:
        if head < n_q:
            n = (n.cast[DType.float32]() * a.q_scale).cast[DType.bfloat16]()
    # Every lane shuffles: a warp mixes K and V rows.
    var partner = n if poison == 3 else warp.shuffle_xor(n, LANES // 2)
    var at = pos + Int(poison == 2 and head >= n_q)
    var page = Int(
        a.lut.unsafe_offset(bi * Int(a.lut_cols) + at // page_size)[]
    )
    var kv = (
        (page * Int(a.page_rows) + at % page_size) * n_kv * HEAD_DIM
        + (head - n_q) % n_kv * HEAD_DIM
        + d
    )
    if head >= n_q + n_kv:
        a.v_rows.unsafe_offset(kv).unsafe_store(cast_saturating[cache_dtype](x))
        return
    var lo = d < half
    var re = n if lo else partner
    var im = partner if lo else n
    var freq = a.freqs.unsafe_offset(
        pos * HEAD_DIM + 2 * (d % half)
    ).unsafe_load[width=2 * VEC]()
    var r_re, r_im = rope_value(re.interleave(im), freq).deinterleave()
    var roped = r_re if lo else r_im
    if head < n_q:
        a.q_out.unsafe_offset(
            token * n_q * HEAD_DIM + head * HEAD_DIM + d
        ).unsafe_store[alignment=16](roped)
    else:
        a.k_rows.unsafe_offset(kv).unsafe_store(
            cast_saturating[cache_dtype](roped)
        )


def qk_norm_rope_store[
    n_q: Int,
    n_kv: Int,
    page_size: Int,
    poison: Int = 0,
](a: QkArgs, ctx: DeviceContext) raises:
    """Writes the roped Q and stores the roped K and the V.

    The projection's rows and the Q output are 16-byte aligned. `poison`
    plants a fault for the tests.
    """
    var lanes = qk_lanes[n_q, n_kv](Int(a.tokens))
    if lanes == 0:
        return
    ctx.enqueue_function[
        type_of(a).kernel[
            n_q=n_q, n_kv=n_kv, page_size=page_size, poison=poison
        ]
    ](
        a,
        execution_config=GridBlockLaunchConfig(
            grid_dim=ceildiv(lanes, THREADS),
            block_dim=THREADS,
        ),
    )
