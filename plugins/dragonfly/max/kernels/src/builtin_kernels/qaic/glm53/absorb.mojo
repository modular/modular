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
"""

from std.math import ceildiv
from std.utils import StaticTuple

from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_std.vtcm import VTCMAllocator

from ..softmax.reduce import reduce_add
from ..utils import extract_word, fmac_sf_hf, splat_word_hf
from qaic_std.dma import DMAOps
from .common import NUM_COMPUTE_THREADS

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
