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
"""The absorbed-MLA decode products of a GLM-5.3-Flash DSA layer, one token:
`q_latent[h] = q[h] @ w_uk[h]` before the attention and
`out[h] = o_latent[h] @ w_uv[h]^T` after it, for every local head in one
stage each.

Target: AI100 (aic100) and AI200 (aic200). Cores and HVX threads come from the
target; the work is dealt over every compute thread of every core.

`kv_b_proj`'s weight is `[heads * (qk + v), latent]` fp16, head `h`'s `w_uk`
the `qk` rows at `h * (qk + v)` and its `w_uv` the `v` rows after them. Both
products read each weight exactly once, so a layer's cost is its DDR time.

`absorb_q_body` (`w_uk`, a `[qk, latent]` block per head, reduced over its
rows): a unit is one head's column group of `_Q_COL_VECS` HVX vectors. Its
`qk` rows are read as a 2-D transfer in chunks of 64 rows, double buffered,
and accumulated as `acc += q[d] * row_d`, `q[d]` broadcast from the register
holding 64 of them. The accumulator is the fp32 vector pair of `fmac_sf_hf`,
whose lanes come out as the even then the odd ones, put back in order at the
end.

`absorb_o_body` (`w_uv`, `[v, latent]` per head, a row dot per output): a unit
is one head's group of `_O_UNIT_ROWS` rows, read contiguously in tiles of
`_O_TILE_ROWS` rows, double buffered, each dotted with the head's
`o_latent` row. This is `gemv_impl`'s loop with a per-head activation.

Both accumulate in fp32 and round once to fp16, as the generic batched matmul
does. No unit shares data with another, so a stage needs no barrier inside.

`glm53_absorb_rows` is a launch of its own for the stock graph op,
which takes both weights with a row per output, `[heads, outer, inner]`,
and any number of tokens.
"""

from std.math import ceildiv, divmod
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration
from qaic_max.sync import _syncht
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..matmul.device_adapter import (
    matmul_hmx_batched_body,
    matmul_scratch_sizes,
)
from ..softmax.reduce import reduce_add
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    extract_word,
    fmac_sf_hf,
    global_barrier,
    splat_word_hf,
)
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from .common import NUM_COMPUTE_THREADS
from .dsa_prefill import head_transpose_pad_body

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]

comptime _LANES: Int = 64
"""fp16 lanes of one HVX vector."""
comptime _WORDS: Int = 32
"""32-bit words of one HVX vector: two `q` values each."""
comptime _F16: Int = 2
comptime _F32: Int = 4

comptime _Q_CHUNK_ROWS: Int = _LANES
"""Rows of a `w_uk` block one pass folds: the `q` values one vector holds."""
comptime _Q_COL_VECS: Int = 2
"""Vectors of columns a `q` unit owns: 128 columns, 256-byte row pieces."""

comptime _O_UNIT_ROWS: Int = 32
"""`w_uv` rows one `o` unit produces."""
comptime _O_TILE_ROWS: Int = 8
"""Rows per transfer of an `o` unit, the accumulators' unroll."""

comptime _R_CHUNK_TOKENS: Int = 32
"""Tokens per transfer of `absorb_rows_body`.
A decode step of 32 sequences is one chunk."""

comptime GLM53_ABSORB_HMX_MIN_ROWS: Int = 32
"""Query rows from which `glm53_absorb_rows` uses HMX.
On an idle AI100 at 16 heads the two paths cross between 16 and 24 rows
(`ab_absorb_*` of `bench_glm53_stock_indexer.mojo`).
The switch waits for 32, since HMX gains only about 15% at 24 rows
and other head counts weren't measured."""


@inline(.always)
def _align(x: Int) -> Int:
    return (x + HVX_VECTOR_SIZE - 1) // HVX_VECTOR_SIZE * HVX_VECTOR_SIZE


@__llvm_metadata(`llvm.hexagon_hvx`)
def _fold_chunk(
    acc_slot: F32Ptr,
    rows: F16Ptr,
    q: I32Ptr,
):
    """`acc[c] += sum_r q[r] * rows[r, c]` over a 64-row chunk of
    `_Q_COL_VECS * 64` columns. `q` holds the chunk's 64 fp16 values as 32
    words; the accumulators travel through `acc_slot`, in the pair order of
    `fmac_sf_hf`. HVX only: the attribute keeps the unrolled body out of the
    DMA thread's context."""
    comptime width = _Q_COL_VECS * _LANES
    var acc = StaticTuple[SIMD[.float32, _LANES], _Q_COL_VECS](
        fill=SIMD[.float32, _LANES](0)
    )
    comptime for c in range(_Q_COL_VECS):
        acc[c] = acc_slot.unsafe_load[width=_LANES](c * _LANES)
    var qv = q.unsafe_load[width=_WORDS](0)
    comptime for i in range(_WORDS):
        var word = extract_word[i](qv)
        var lo = word & Int32(0xFFFF)
        var hi = (word >> 16) & Int32(0xFFFF)
        var even = splat_word_hf(lo | (lo << 16))
        var odd = splat_word_hf(hi | (hi << 16))
        comptime for c in range(_Q_COL_VECS):
            acc[c] = fmac_sf_hf[.float16, _LANES](
                acc[c],
                even,
                rows.unsafe_load[width=_LANES](2 * i * width + c * _LANES),
            )
            acc[c] = fmac_sf_hf[.float16, _LANES](
                acc[c],
                odd,
                rows.unsafe_load[width=_LANES](
                    (2 * i + 1) * width + c * _LANES
                ),
            )
    comptime for c in range(_Q_COL_VECS):
        acc_slot.unsafe_store[width=_LANES](c * _LANES, acc[c])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _store_columns(out_v: F16Ptr, acc_slot: F32Ptr):
    """Puts the accumulators' even and odd halves back in column order and
    rounds to fp16."""
    comptime for c in range(_Q_COL_VECS):
        var pair = acc_slot.unsafe_load[width=_LANES](c * _LANES)
        var ordered = pair.slice[_WORDS, offset=0]().interleave(
            pair.slice[_WORDS, offset=_WORDS]()
        )
        out_v.unsafe_store[width=_LANES](
            c * _LANES, ordered.cast[DType.float16]()
        )


@inline(.never)
def absorb_q_body[
    num_cores: Int, rope_dim: Int = 0
](
    q: F16Ptr,
    kv_b: F16Ptr,
    q_latent: F16Ptr,
    heads: Int,
    qk: Int,
    v: Int,
    latent: Int,
):
    """`q_latent[h, :] = q[h, :] @ kv_b[h * (qk + v) : + qk, :]` for every
    head; `q` is `[heads, qk]`, `q_latent` `[heads, latent]`, fp16.

    With a `rope_dim` above 0 a head also has a rope part, last: `q` is
    `[heads, qk + rope_dim]` and `q_latent` `[heads, latent + rope_dim]`.
    Only the `qk` nope columns are read and the `latent` columns written;
    the rope columns are the rope stage's."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    comptime width = _Q_COL_VECS * _LANES
    comptime chunk_bytes = _Q_CHUNK_ROWS * width * _F16
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    var groups = latent // width
    var units = heads * groups
    var workers = cores * NUM_COMPUTE_THREADS
    var worker = core * NUM_COMPUTE_THREADS + tid
    if worker >= units:
        return

    var q_bytes = _align(qk * _F16)
    var per_thread = (
        q_bytes + 2 * chunk_bytes + _align(width * _F32) + _align(width * _F16)
    )
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var q_v = base.unsafe_bitcast[Float16]()
    var bufs = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        base.unsafe_offset(q_bytes),
        base.unsafe_offset(q_bytes + chunk_bytes),
    )
    var acc_slot = base.unsafe_offset(q_bytes + 2 * chunk_bytes).unsafe_bitcast[
        Float32
    ]()
    var out_v = base.unsafe_offset(
        q_bytes + 2 * chunk_bytes + _align(width * _F32)
    ).unsafe_bitcast[Float16]()

    var chunks = qk // _Q_CHUNK_ROWS
    for unit in range(worker, units, workers):
        var h = unit // groups
        var col = (unit - h * groups) * width
        var head_rows = kv_b.unsafe_offset(h * (qk + v) * latent + col)

        var h_q = DMAOps.submit_linear_copy(
            UInt32(tid),
            q.unsafe_offset(h * (qk + rope_dim)).unsafe_bitcast[UInt8](),
            qk * _F16,
            base,
            0,
        )
        var handle = DMAOps.submit_2d_unsafe(
            UInt32(tid),
            head_rows.unsafe_bitcast[UInt8](),
            bufs[0],
            UInt32(_Q_CHUNK_ROWS),
            UInt32(width * _F16),
            UInt32(width * _F16),
            UInt32(latent * _F16),
            True,
            0,
        )
        _ = DMAOps.wait(h_q)
        for i in range(width // _LANES):
            acc_slot.unsafe_store[width=_LANES](
                i * _LANES, SIMD[.float32, _LANES](0)
            )
        for c in range(chunks):
            var next: UInt32 = 0
            if c + 1 < chunks:
                next = DMAOps.submit_2d_unsafe(
                    UInt32(tid),
                    head_rows.unsafe_offset(
                        (c + 1) * _Q_CHUNK_ROWS * latent
                    ).unsafe_bitcast[UInt8](),
                    bufs[(c + 1) % 2],
                    UInt32(_Q_CHUNK_ROWS),
                    UInt32(width * _F16),
                    UInt32(width * _F16),
                    UInt32(latent * _F16),
                    True,
                    0,
                )
            _ = DMAOps.wait(handle)
            handle = next
            _fold_chunk(
                acc_slot,
                bufs[c % 2].unsafe_bitcast[Float16](),
                q_v.unsafe_offset(c * _Q_CHUNK_ROWS).unsafe_bitcast[Int32](),
            )
        _store_columns(out_v, acc_slot)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                out_v.unsafe_bitcast[UInt8](),
                width * _F16,
                q_latent.unsafe_offset(
                    h * (latent + rope_dim) + col
                ).unsafe_bitcast[UInt8](),
                0,
            )
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dot_tile(out_v: F16Ptr, x: F16Ptr, rows: F16Ptr, latent: Int):
    """`out_v[u] = x . rows[u, :]` for the tile's `_O_TILE_ROWS` rows, fp32
    accumulation, rounded to fp16."""
    var acc = StaticTuple[SIMD[.float32, _LANES], _O_TILE_ROWS](
        fill=SIMD[.float32, _LANES](0)
    )
    for k in range(0, latent, _LANES):
        var xv = x.unsafe_load[width=_LANES](k)
        comptime for u in range(_O_TILE_ROWS):
            acc[u] = fmac_sf_hf[.float16, _LANES](
                acc[u], xv, rows.unsafe_load[width=_LANES](u * latent + k)
            )
    var vals = SIMD[.float16, _O_TILE_ROWS](0)
    comptime for u in range(_O_TILE_ROWS):
        vals[u] = reduce_add(acc[u])[0].cast[DType.float16]()
    out_v.unsafe_store[width=_O_TILE_ROWS](0, vals)


@inline(.never)
def absorb_o_body[
    num_cores: Int
](
    o_latent: F16Ptr,
    kv_b: F16Ptr,
    result: F16Ptr,
    heads: Int,
    qk: Int,
    v: Int,
    latent: Int,
):
    """`result[h, r] = o_latent[h, :] . kv_b[h * (qk + v) + qk + r, :]` for every
    head and `r` in `[0, v)`; `o_latent` is `[heads, latent]`, `result`
    `[heads, v]`, fp16."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    var groups = v // _O_UNIT_ROWS
    var units = heads * groups
    var workers = cores * NUM_COMPUTE_THREADS
    var worker = core * NUM_COMPUTE_THREADS + tid
    if worker >= units:
        return

    var x_bytes = _align(latent * _F16)
    var tile_bytes = _O_TILE_ROWS * latent * _F16
    var per_thread = (
        x_bytes + 2 * _align(tile_bytes) + _align(_O_UNIT_ROWS * _F16)
    )
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var x_v = base.unsafe_bitcast[Float16]()
    var bufs = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        base.unsafe_offset(x_bytes),
        base.unsafe_offset(x_bytes + _align(tile_bytes)),
    )
    var out_v = base.unsafe_offset(
        x_bytes + 2 * _align(tile_bytes)
    ).unsafe_bitcast[Float16]()

    comptime tiles = _O_UNIT_ROWS // _O_TILE_ROWS
    for unit in range(worker, units, workers):
        var h = unit // groups
        var row0 = (unit - h * groups) * _O_UNIT_ROWS
        var w_rows = kv_b.unsafe_offset(
            (h * (qk + v) + qk + row0) * latent
        ).unsafe_bitcast[UInt8]()

        var h_x = DMAOps.submit_linear_copy(
            UInt32(tid),
            o_latent.unsafe_offset(h * latent).unsafe_bitcast[UInt8](),
            latent * _F16,
            base,
            0,
        )
        var handle = DMAOps.submit_linear_copy(
            UInt32(tid), w_rows, tile_bytes, bufs[0], 0
        )
        _ = DMAOps.wait(h_x)
        comptime for t in range(tiles):
            var next: UInt32 = 0
            comptime if t + 1 < tiles:
                next = DMAOps.submit_linear_copy(
                    UInt32(tid),
                    w_rows.unsafe_offset((t + 1) * tile_bytes),
                    tile_bytes,
                    bufs[(t + 1) % 2],
                    0,
                )
            _ = DMAOps.wait(handle)
            handle = next
            _dot_tile(
                out_v.unsafe_offset(t * _O_TILE_ROWS),
                x_v,
                bufs[t % 2].unsafe_bitcast[Float16](),
                latent,
            )
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                out_v.unsafe_bitcast[UInt8](),
                _O_UNIT_ROWS * _F16,
                result.unsafe_offset(h * v + row0).unsafe_bitcast[UInt8](),
                0,
            )
        )


def check_absorb_dims(heads: Int, qk: Int, v: Int, latent: Int) raises:
    """Raises unless the stages' fixed tiles cover the shapes."""
    if (
        heads <= 0
        or qk % _Q_CHUNK_ROWS != 0
        or latent % (_Q_COL_VECS * _LANES) != 0
        or v % _O_UNIT_ROWS != 0
        or latent % _LANES != 0
    ):
        raise Error(
            "glm53 absorb: need qk a multiple of ",
            _Q_CHUNK_ROWS,
            ", latent of ",
            _Q_COL_VECS * _LANES,
            " and v of ",
            _O_UNIT_ROWS,
            "; got qk ",
            qk,
            ", v ",
            v,
            ", latent ",
            latent,
        )


# ===----------------------------------------------------------------------=== #
# The products of the stock graph op, over any number of tokens.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _rows_thread_bytes(rows: Int, inner: Int) -> Int:
    """VTCM one thread of `absorb_rows_body` uses for groups of `rows`."""
    return (
        rows * inner * _F16
        + 2 * _R_CHUNK_TOKENS * inner * _F16
        + 2 * _R_CHUNK_TOKENS * rows * _F16
    )


@inline(.never)
def absorb_rows_body[
    num_cores: Int
](
    x: ImmPointer[Float16, _],
    w: ImmPointer[Float16, _],
    result: MutPointer[Float16, _],
    tokens: Int,
    heads: Int,
    inner: Int,
    outer: Int,
    x_stride: Int,
    out_stride: Int,
):
    """`result[t, h, r] = x[t, h, :] . w[h, r, :]`
    for every token and head and `r` in `[0, outer)`, fp16.

    `w` is `[heads, outer, inner]`.
    `x` rows are `x_stride` wide, of which the leading `inner` are read,
    and `result` rows are `out_stride` wide,
    of which the leading `outer` are written.

    A unit is one head's group of weight rows, as in `absorb_o_body`.
    The group stays in VTCM while the tokens stream past it,
    so a launch reads each weight from DDR once at any token count."""
    var tid = npu_thread_idx()
    if tid >= NUM_COMPUTE_THREADS:
        return
    var workers = min(num_cores, npu_num_cores()) * NUM_COMPUTE_THREADS
    var worker = npu_core_idx() * NUM_COMPUTE_THREADS + tid
    # The largest group that still gives every thread a unit,
    # since each unit reads its head's `x` rows again.
    var rows = _O_UNIT_ROWS
    while outer % (2 * rows) == 0 and heads * (outer // (2 * rows)) >= workers:
        rows *= 2
    var groups = outer // rows
    var units = heads * groups
    if worker >= units:
        return

    var per_thread = _rows_thread_bytes(rows, inner)
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var x_bytes = _R_CHUNK_TOKENS * inner * _F16
    var out_bytes = _R_CHUNK_TOKENS * rows * _F16
    var tile_bytes = _O_TILE_ROWS * inner * _F16
    var x_v = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        base, base.unsafe_offset(x_bytes)
    )
    var out_v = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        base.unsafe_offset(2 * x_bytes),
        base.unsafe_offset(2 * x_bytes + out_bytes),
    )
    var w_v = base.unsafe_offset(2 * x_bytes + 2 * out_bytes)

    var tiles = rows // _O_TILE_ROWS
    var chunks = ceildiv(tokens, _R_CHUNK_TOKENS)
    for unit in range(worker, units, workers):
        var h, group = divmod(unit, groups)
        var row0 = group * rows
        var w_rows = w.unsafe_offset((h * outer + row0) * inner).unsafe_bitcast[
            UInt8
        ]()

        var h_x = _load_token_rows(
            tid, x, x_v[0], 0, tokens, heads, h, inner, x_stride
        )
        var h_w = DMAOps.submit_linear_copy(
            UInt32(tid), w_rows, tile_bytes, w_v, 0
        )
        var h_out: UInt32 = 0
        for c in range(chunks):
            var n = min(_R_CHUNK_TOKENS, tokens - c * _R_CHUNK_TOKENS)
            var next_x: UInt32 = 0
            # The first chunk starts its successor after the weights,
            # so that handles are waited on in submission order.
            if c > 0 and c + 1 < chunks:
                next_x = _load_token_rows(
                    tid,
                    x,
                    x_v[(c + 1) % 2],
                    c + 1,
                    tokens,
                    heads,
                    h,
                    inner,
                    x_stride,
                )
            _ = DMAOps.wait(h_x)
            var x_c = x_v[c % 2].unsafe_bitcast[Float16]()
            var out_c = out_v[c % 2].unsafe_bitcast[Float16]()
            for t in range(tiles):
                if c == 0:
                    var next_w: UInt32 = 0
                    if t + 1 < tiles:
                        next_w = DMAOps.submit_linear_copy(
                            UInt32(tid),
                            w_rows.unsafe_offset((t + 1) * tile_bytes),
                            tile_bytes,
                            w_v.unsafe_offset((t + 1) * tile_bytes),
                            0,
                        )
                    elif chunks > 1:
                        next_x = _load_token_rows(
                            tid,
                            x,
                            x_v[1],
                            1,
                            tokens,
                            heads,
                            h,
                            inner,
                            x_stride,
                        )
                    _ = DMAOps.wait(h_w)
                    h_w = next_w
                var w_tile = w_v.unsafe_offset(t * tile_bytes).unsafe_bitcast[
                    Float16
                ]()
                for i in range(n):
                    _dot_tile(
                        out_c.unsafe_offset(i * rows + t * _O_TILE_ROWS),
                        x_c.unsafe_offset(i * inner),
                        w_tile,
                        inner,
                    )
            h_x = next_x
            # The next chunk but one computes into this slot.
            if c > 0:
                _ = DMAOps.wait(h_out)
            # The vector stores land before the DMA reads them back.
            _syncht()
            h_out = DMAOps.submit_2d(
                UInt32(tid),
                out_v[c % 2],
                result.unsafe_offset(
                    (c * _R_CHUNK_TOKENS * heads + h) * out_stride + row0
                ).unsafe_bitcast[UInt8](),
                UInt32(n),
                UInt32(rows * _F16),
                UInt32(heads * out_stride * _F16),
                UInt32(rows * _F16),
                0,
            )
        _ = DMAOps.wait(h_out)


@inline(.always)
def _load_token_rows(
    tid: Int,
    x: ImmPointer[Float16, _],
    into: MutPointer[UInt8, _],
    chunk: Int,
    tokens: Int,
    heads: Int,
    head: Int,
    inner: Int,
    x_stride: Int,
) -> UInt32:
    """Starts the transfer of one head's `x` rows of token chunk `chunk`.

    The row stride of 64 heads is over the 16-bit field of a 2-D descriptor,
    and `submit_2d` then copies row by row."""
    var t0 = chunk * _R_CHUNK_TOKENS
    return DMAOps.submit_2d(
        UInt32(tid),
        x.unsafe_offset((t0 * heads + head) * x_stride).unsafe_bitcast[UInt8](),
        into,
        UInt32(min(_R_CHUNK_TOKENS, tokens - t0)),
        UInt32(inner * _F16),
        UInt32(inner * _F16),
        UInt32(heads * x_stride * _F16),
        0,
    )


def absorb_rows_kernel[
    num_cores: Int
](
    x: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    w: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    result: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    tokens: Int,
    heads: Int,
    inner: Int,
    outer: Int,
    x_stride: Int,
    out_stride: Int,
):
    """Launches `absorb_rows_body`."""
    absorb_rows_body[num_cores](
        x, w, result, tokens, heads, inner, outer, x_stride, out_stride
    )


def absorb_rows_hmx_kernel[
    num_cores: Int, x_pad: Int, out_pad: Int
](
    x: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    w: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    result: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    x_h: F16Ptr,
    out_h: F16Ptr,
    b_scratch: F16Ptr,
    tokens: Int,
    heads: Int,
    inner: Int,
    outer: Int,
):
    """The product of `absorb_rows_body` as one HMX matmul per head,
    between two transposes of the token and head axes.

    `x_h` `[heads, tokens, inner]` and `out_h` `[heads, tokens, outer]`
    are scratch, as is `b_scratch` of the matmul (`matmul_scratch_sizes`)."""
    # The shared bodies take mutable pointers and only read these two.
    head_transpose_pad_body[num_cores, True, x_pad](
        x_h,
        x.unsafe_mut_cast[True]().as_unsafe_any_origin(),
        tokens,
        heads,
        inner,
    )
    global_barrier[num_cores]()
    matmul_hmx_batched_body[.float16, num_cores, True](
        out_h.unsafe_bitcast[UInt8](),
        x_h.unsafe_bitcast[UInt8](),
        w.unsafe_mut_cast[True]()
        .as_unsafe_any_origin()
        .unsafe_bitcast[UInt8](),
        heads,
        tokens,
        inner,
        outer,
        tokens * inner,
        outer * inner,
        tokens * outer,
        b_scratch.unsafe_bitcast[UInt8](),
    )
    global_barrier[num_cores]()
    head_transpose_pad_body[num_cores, False, out_pad](
        result.as_unsafe_any_origin(), out_h, tokens, heads, outer
    )


def check_absorb_rows_dims(heads: Int, inner: Int, outer: Int) raises:
    """Raises unless the tiles of `absorb_rows_body` cover the shapes."""
    if (
        heads <= 0
        or inner <= 0
        or outer <= 0
        or inner % _LANES != 0
        or outer % _O_UNIT_ROWS != 0
    ):
        raise Error(
            (
                "glm53 absorb rows: need a weight [heads, rows, columns] with"
                " rows a multiple of "
            ),
            _O_UNIT_ROWS,
            " and columns of ",
            _LANES,
            ", got [",
            heads,
            ", ",
            outer,
            ", ",
            inner,
            "]",
        )
    # A group is at most one head's rows.
    var needed = NUM_COMPUTE_THREADS * _rows_thread_bytes(outer, inner)
    if needed > DRAGONFLY_VTCM_BYTES:
        raise Error(
            "glm53 absorb rows: one head's [",
            outer,
            ", ",
            inner,
            "] weight per thread needs ",
            needed,
            " bytes of VTCM, over the ",
            DRAGONFLY_VTCM_BYTES,
            " a core has",
        )


def glm53_absorb_rows[
    x_pad: Int = 0,
    out_pad: Int = 0,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    hmx_min_rows: Int = GLM53_ABSORB_HMX_MIN_ROWS,
](
    ctx: DeviceContext,
    x: ImmPointer[Float16, _],
    w: ImmPointer[Float16, _],
    result: MutPointer[Float16, _],
    tokens: Int,
    heads: Int,
    inner: Int,
    outer: Int,
) raises:
    """Launches `result[t, h, r] = x[t, h, :] . w[h, r, :]`.

    `x` is `[tokens, heads, inner + x_pad]`,
    `w` `[heads, outer, inner]`,
    and `result` `[tokens, heads, outer + out_pad]`, all fp16.
    The pad columns are neither read nor written.

    From `hmx_min_rows` tokens on, the product runs on HMX,
    when a row of all heads fits the stride field of the transposes' 2-D DMA.
    Otherwise `absorb_rows_body` computes it, at any token count."""
    check_absorb_rows_dims(heads, inner, outer)
    if tokens == 0:
        return
    var widest = heads * max(inner + x_pad, outer + out_pad) * _F16
    if tokens >= hmx_min_rows and widest <= Int(UINT16_MAX_U32):
        var x_h = ctx.enqueue_create_buffer[.float16](tokens * heads * inner)
        var out_h = ctx.enqueue_create_buffer[.float16](tokens * heads * outer)
        var b_scratch = ctx.enqueue_create_buffer[.float16](
            matmul_scratch_sizes[.float16](tokens, inner, outer, num_cores)[1]
        )
        var hmx = ctx.compile_function[
            absorb_rows_hmx_kernel[num_cores, x_pad, out_pad]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            hmx,
            x.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            w.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            result.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            x_h.unsafe_ptr().as_unsafe_any_origin(),
            out_h.unsafe_ptr().as_unsafe_any_origin(),
            b_scratch.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            heads,
            inner,
            outer,
        )
        # The launch holds untracked pointers into the scratch buffers.
        _ = x_h^
        _ = out_h^
        _ = b_scratch^
        return
    var hvx = ctx.compile_function[absorb_rows_kernel[num_cores]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        hvx,
        x.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        w.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        result.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        tokens,
        heads,
        inner,
        outer,
        inner + x_pad,
        outer + out_pad,
    )
