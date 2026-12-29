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
"""`moe.glm53.decode`: a single device's share of a GLM-5.3-Flash MoE layer in
one launch, for decode.

Target: AI100 (aic100) and AI200 (aic200). Cores, HVX threads and the VTCM
budget come from the target (`DRAGONFLY_NUM_CORES`, `num_hvx_threads`,
`DRAGONFLY_VTCM_BYTES`); no phase uses HMX.

`layers/moe.py` builds the layer from separate ops: the fp32 router logits
(`moe.glm53.router.matmul_f32`), the sigmoid, the `noaux_tc` selection on the
scores plus `e_score_correction_bias`, the renormalised top-k weights times
`routed_scaling_factor`, `moe.create.indices`, the expert-order gather, the
MXFP4 experts' gate, up and down (`matmul.grouped.ragged.mxfp4`) around the
clamped SwiGLU, the un-permute gather and `moe.combine`, the MXFP8 shared
expert (`matmul.mxfp8` three times around its own SwiGLU), and the sum of
the two. This op computes the same partial `[T, hidden]` (the decoder
all-reduces it), in five phases with a barrier over every core between them:

1. Router. Each core stages its contiguous slice of the experts' gate rows
   and the token rows in VTCM, widens both to fp32 (exact), and runs the
   stand-alone router's dot product (`router_matmul._router_tile`); the
   sigmoid of its logits goes to a DDR score scratch.
2. Route. Every core routes every row from the scores (rows over its HVX
   threads), then counting-sorts the slots (`gemma4_moe_route._counting_sort`,
   `moe.create.indices`'s pass); core 0 publishes the routing tables and
   every core gathers its share of the expert-order rows.
3. Gate and up (`ffn_layer_gemv._layer_phase1`): the shared expert's MXFP8
   tiles and the active experts' MXFP4 tiles over one worker space, gate and
   up read from their own grids (`split_gu`).
4. Down (`ffn_layer_gemv._layer_phase2_experts`): the clamped SwiGLU in
   fp32 (`get_ffn_activation["silu", limit]`), then the shared down tiles
   over every token and runs of each active expert's down tiles over all of
   its rows (a tile decoded once per expert, not once per routed slot),
   into a shared scratch and expert-order partials.
5. Combine. `output = combine(partials) + shared` in fp16: `moe.combine`'s
   arithmetic, then the graph's add.

Every phase moves DDR data by UDMA and computes on VTCM only: a direct load
or store to DDR from these kernels can stall a thread (the first version of
this op hung in its gate|up phase storing the last tile of a scratch row).

Rows beyond what one pass of phases 3 and 4 can hold (`glm53_moe_rows_per_pass`:
the per-worker tile cap and VTCM) run as further passes of all five phases in
the same launch. Decode batches fit one pass on aic100 up to 31 rows.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.math import align_up, ceildiv, exp, iota, max
from std.memory import bitcast
from std.utils import StaticTuple
from std.utils.numerics import min_or_neg_inf

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    NPU_NUM_THREADS,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..ffn_mega_moe.ffn_activation import ffn_clamped_silu, get_ffn_activation
from ..ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP8,
    _layer_phase1,
    _layer_phase2_experts,
    _phase1_vtcm_bytes,
    _phase2_experts_vtcm_bytes,
    _w_chunk_bytes,
)
from ..gemma4_moe_route import _counting_sort, _counting_sort_distinct
from ..softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32
from ..softmax.reduce import reduce_add, reduce_max
from ..gemv_mxfp6 import _CHUNK_K, _TILE_ROWS
from ..grouped_matmul_ragged.grouped_gemv_mxfp6 import _MAX_TILES_PER_WORKER
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    _prefetch_code_box,
    global_barrier,
)
from qaic_max.dma import DMAOps
from .common import NUM_COMPUTE_THREADS, split_range
from .layer_trace import (
    ST_BAR_MOE_PHASE1,
    ST_BAR_MOE_PHASE2,
    ST_BAR_MOE_ROUTE,
    ST_BAR_MOE_ROUTER,
    ST_MOE_COMBINE,
    ST_MOE_PHASE1,
    ST_MOE_PHASE2,
    ST_MOE_ROUTE,
    ST_MOE_ROUTER,
    ST_RT_LOAD,
    ST_RT_ROUTE,
    ST_RT_SORT,
    ST_RT_TABLES,
    glm53_stamp,
)
from .multi_gemv import resident_router_w, resident_wait_landed
from .router_matmul import _router_tile

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime _F16_LANES: Int = HVX_VECTOR_SIZE // 2
"""fp16 lanes per HVX vector, the widening step."""

comptime _SUM_LANES: Int = HVX_VECTOR_SIZE // 4
"""fp16 lanes per vector of the combine."""

comptime GLM53_MOE_MAX_ROWS_PER_PASS: Int = 64
"""Upper bound of `glm53_moe_rows_per_pass`."""

comptime _DOT_LANES: Int = HVX_VECTOR_SIZE // 4
"""fp32 lanes of `router_matmul._router_tile`'s accumulator."""

comptime _ROUTER_CHUNK_ROWS: Int = 3
"""Router rows per transfer of the pipelined router load: small enough that
the first rows land early, large enough that the transfer count stays low.
Untuned on aic200."""

comptime _ROUTER_IN_FLIGHT: Int = 8
"""Most router row transfers a thread keeps in flight."""


@always_inline
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


def _router_vtcm_bytes(num_cores: Int, E: Int, rows: Int, hidden: Int) -> Int:
    """VTCM the router phase takes on a core with the widest expert slice."""
    var width = ceildiv(E, num_cores)
    return (
        _vtcm(width * hidden * 6)
        + _vtcm(rows * hidden * 6)
        + _vtcm(rows * width * 4)
    )


def _combine_vtcm_bytes(
    num_cores: Int, rows: Int, top_k: Int, hidden: Int
) -> Int:
    """VTCM the combine phase takes on a core with the widest column run."""
    var total = rows * top_k
    var cols = ceildiv(hidden // _SUM_LANES, num_cores) * _SUM_LANES
    return (
        _vtcm(total * cols * 2)
        + 2 * _vtcm(rows * cols * 2)
        + _vtcm(total * 2)
        + _vtcm(total * 4)
    )


def _route_vtcm_bytes(E: Int, rows: Int, top_k: Int) -> Int:
    """VTCM the route phase takes: scores, bias, per-thread biased rows, the
    selection and the counting sort's tables."""
    var total = rows * top_k
    return (
        _vtcm(rows * E * 4)
        + _vtcm(E * 4)
        + NUM_COMPUTE_THREADS * _vtcm(E * 4)
        + 4 * _vtcm(total * 4)
        + _vtcm(total * 2)
        + 3 * _vtcm((E + 1) * 4)
        + _vtcm(2 * 4)
    )


def glm53_moe_pass_fits(
    num_cores: Int,
    E: Int,
    top_k: Int,
    rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Bool:
    """Whether one pass of the five phases holds `rows` rows: phase 3's tile
    units per worker under `_MAX_TILES_PER_WORKER` and every phase within
    VTCM."""
    var total = rows * top_k
    var workers = num_cores * NUM_COMPUTE_THREADS
    var units = ceildiv(2 * _round_up(inter, _TILE_ROWS), _TILE_ROWS) + min(
        E, total
    ) * ceildiv(2 * _round_up(moe_dim, _TILE_ROWS), _TILE_ROWS)
    if ceildiv(units, workers) > _MAX_TILES_PER_WORKER:
        return False
    var budget = DRAGONFLY_VTCM_BYTES - GENERIC_VTCM_SLACK
    return (
        _phase1_vtcm_bytes(hidden, E, rows + total, True) <= budget
        and _phase2_experts_vtcm_bytes[FFN_W_MXFP8, FFN_W_MXFP4](
            workers, hidden, inter, moe_dim, E, rows, total
        )
        <= budget
        and _router_vtcm_bytes(num_cores, E, rows, hidden) <= budget
        and _route_vtcm_bytes(E, rows, top_k) <= budget
        and _combine_vtcm_bytes(num_cores, rows, top_k, hidden) <= budget
    )


def glm53_moe_rows_per_pass(
    num_cores: Int,
    E: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Int:
    """The most rows one pass holds (`glm53_moe_pass_fits`), at most
    `GLM53_MOE_MAX_ROWS_PER_PASS`; 0 when not even one row fits."""
    var rows = 0
    while rows < GLM53_MOE_MAX_ROWS_PER_PASS and glm53_moe_pass_fits(
        num_cores, E, top_k, rows + 1, hidden, inter, moe_dim
    ):
        rows += 1
    return rows


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_f16(dst: F32Ptr, src: F16Ptr, begin: Int, end: Int):
    """`dst[i] = src[i]` widened to fp32 for `i` in `[begin, end)`, whole
    vectors (both bounds multiples of `_F16_LANES`)."""
    for i in range(begin, end, _F16_LANES):
        dst.unsafe_store[width=_F16_LANES](
            i, src.unsafe_load[width=_F16_LANES](i).cast[.float32]()
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _router_dots[
    R: Int
](x32: F32Ptr, w16: F16Ptr, hidden: Int) -> StaticTuple[Float32, R]:
    """`x32 . w16[r]` for `R` consecutive fp16 rows, with
    `router_matmul._router_tile`'s arithmetic: each weight widened to fp32
    (exact) as it is read, then the same lane-wise products and sums in the
    same order, so each result is that tile's to the bit without an fp32 copy
    of the weights. The rows' sums are independent chains in one loop, which
    hides the vector add's latency."""
    var acc = StaticTuple[SIMD[.float32, _DOT_LANES], R]()
    comptime for r in range(R):
        acc[r] = SIMD[.float32, _DOT_LANES](0)
    for k in range(0, hidden, 2 * _DOT_LANES):
        var x_lo = x32.unsafe_load[width=_DOT_LANES, alignment=HVX_VECTOR_SIZE](
            k
        )
        var x_hi = x32.unsafe_load[width=_DOT_LANES, alignment=HVX_VECTOR_SIZE](
            k + _DOT_LANES
        )
        comptime for r in range(R):
            var w = (
                w16.unsafe_offset(r * hidden)
                .unsafe_load[width=2 * _DOT_LANES](k)
                .cast[.float32]()
            )
            var halves = w.split()
            acc[r] += x_lo * rebind[SIMD[.float32, _DOT_LANES]](halves[0])
            acc[r] += x_hi * rebind[SIMD[.float32, _DOT_LANES]](halves[1])
    var out = StaticTuple[Float32, R]()
    comptime for r in range(R):
        out[r] = reduce_add(acc[r])[0]
    return out


@always_inline
def _sigmoid(x: Float32) -> Float32:
    """`1 / (1 + exp(-x))`, with `exp` kept to non-positive arguments, so a
    large negative logit cannot overflow it."""
    var e = exp(-abs(x))
    return Float32(1.0) / (1 + e) if x >= 0 else e / (1 + e)


@always_inline
def sqrt_softplus_fp32[w: SIMDLength](x: SIMD[.float32, w]) -> type_of(x):
    """`sqrt(softplus(x))`, the `sqrtsoftplus` router score, from multiplies
    and adds (HVX has no fp32 divide, logarithm or square root).

    `softplus(x) = max(x, 0) + log1p(e)` with `e = exp(-|x|)` in `(0, 1]`,
    and `log1p(e) = 2 atanh(e / (2 + e))`, whose series converges within
    fp32 rounding by the `s^11` term. The square root is `y * rsqrt(y)`,
    the reciprocal square root a bit-trick seed and three Newton steps.
    """
    comptime F = SIMD[.float32, w]
    var e = exp_approx_fp32_accurate(-abs(x))
    var s = e * rcp_approx_fp32(e + F(2.0))
    var s2 = s * s
    var series = s * (
        F(1.0)
        + s2
        * (
            F(1.0 / 3.0)
            + s2
            * (
                F(1.0 / 5.0)
                + s2 * (F(1.0 / 7.0) + s2 * (F(1.0 / 9.0) + s2 * F(1.0 / 11.0)))
            )
        )
    )
    var y = max(x, F(0.0)) + F(2.0) * series
    var r = bitcast[.float32, w](
        SIMD[.int32, w](0x5F3759DF) - (bitcast[.int32, w](y) >> 1)
    )
    comptime for _ in range(3):
        r = r * (F(1.5) - F(0.5) * y * r * r)
    return y * r


@always_inline
def router_expert_range[
    resident: Bool
](core: Int, E: Int, num_cores: Int) -> Tuple[Int, Int]:
    """The experts whose logits `core` computes. With `resident` the DMA
    threads of cores 1 and up have streamed their slice of `router_w` into
    VTCM (`glm53_resident_copy`, issued by the layer kernel while core 0 runs
    the feed-forward mapping), and core 0 takes none."""
    comptime if resident:
        if core == 0:
            return (0, 0)
        return split_range(core - 1, E, num_cores - 1)
    else:
        return split_range(core, E, num_cores)


@inline(.never)
def _router_phase[
    num_cores: Int,
    resident: Bool = False,
    sqrt_softplus: Bool = False,
    softmax: Bool = False,
](scores: F32Ptr, x: F16Ptr, router_w: F16Ptr, rows: Int, hidden: Int, E: Int,):
    """Phase 1: `scores[t, e] = sigmoid(x[t] . router_w[e])` over this core's
    slice of the experts (`sqrt_softplus_fp32` of the logit with
    `sqrt_softplus`; the logit itself with `softmax`, see `_route_row`). The dot product is `router_matmul`'s, on
    the same fp32 operands. HVX threads only.

    With `resident` the slice's weights are in VTCM at `resident_router_w()`
    when the layer kernel's flag says so (see `router_expert_range`);
    `router_w` is not read."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var expert_range = router_expert_range[resident](
        Int(npu_core_idx()), E, effective_num_cores
    )
    var e0 = expert_range[0]
    var width = expert_range[1] - e0
    if width <= 0:
        return

    var vtcm = VTCMAllocator()
    var w32 = vtcm.alloc[Float32](width * hidden)
    var x32 = vtcm.alloc[Float32](rows * hidden)
    var w16: F16Ptr
    comptime if resident:
        w16 = resident_router_w()
    else:
        w16 = vtcm.alloc[Float16](width * hidden)
    var x16 = vtcm.alloc[Float16](rows * hidden)
    var logits = vtcm.alloc[Float32](rows * width)

    if tid == 0:
        var h_w = INVALID_UDMA_HANDLE
        comptime if resident:
            resident_wait_landed()
        else:
            h_w = DMAOps.submit_2d_unsafe(
                UInt32(0),
                router_w.unsafe_offset(e0 * hidden).unsafe_bitcast[UInt8](),
                w16.unsafe_bitcast[UInt8](),
                UInt32(width),
                UInt32(hidden * 2),
                UInt32(hidden * 2),
                UInt32(hidden * 2),
                True,
                0,
            )
        var h_x = DMAOps.submit_2d_unsafe(
            UInt32(0),
            x.unsafe_bitcast[UInt8](),
            x16.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
        comptime if not resident:
            _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_x)
    sync_hvx_threads(UInt32(tid))

    var w_vecs = split_range(
        tid, width * hidden // _F16_LANES, NUM_COMPUTE_THREADS
    )
    _widen_f16(w32, w16, w_vecs[0] * _F16_LANES, w_vecs[1] * _F16_LANES)
    var x_vecs = split_range(
        tid, rows * hidden // _F16_LANES, NUM_COMPUTE_THREADS
    )
    _widen_f16(x32, x16, x_vecs[0] * _F16_LANES, x_vecs[1] * _F16_LANES)
    sync_hvx_threads(UInt32(tid))

    var mine = split_range(tid, rows * width, NUM_COMPUTE_THREADS)
    _router_tile(x32, w32, logits, hidden, width, mine[0], mine[1])
    comptime if sqrt_softplus:
        for pair in range(mine[0], mine[1]):
            logits.unsafe_offset(pair)[] = sqrt_softplus_fp32(
                logits.unsafe_offset(pair)[]
            )
    elif not softmax:
        for pair in range(mine[0], mine[1]):
            logits.unsafe_offset(pair)[] = _sigmoid(
                logits.unsafe_offset(pair)[]
            )
    sync_hvx_threads(UInt32(tid))

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(0),
                logits.unsafe_bitcast[UInt8](),
                scores.unsafe_offset(e0).unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(width * 4),
                UInt32(E * 4),
                UInt32(width * 4),
                True,
                0,
            )
        )


@inline(.never)
def _router_phase_pipelined[
    num_cores: Int, sqrt_softplus: Bool = False
](scores: F32Ptr, x: F16Ptr, router_w: F16Ptr, rows: Int, hidden: Int, E: Int,):
    """`_router_phase` with its load and its arithmetic overlapped. Each HVX
    thread owns a contiguous share of the core's experts, loads their router
    rows on its own DMA engine a few rows per transfer, and scores each row
    as it lands (`_router_dot_f16`), so the dot products and scores run while
    the rest of the rows stream in instead of after the whole slice. Every
    score is `_router_phase`'s to the bit. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var expert_range = router_expert_range[False](
        Int(npu_core_idx()), E, min(num_cores, Int(npu_num_cores()))
    )
    var e0 = expert_range[0]
    var width = expert_range[1] - e0
    if width <= 0:
        return

    var vtcm = VTCMAllocator()
    var x32 = vtcm.alloc[Float32](rows * hidden)
    var w16 = vtcm.alloc[Float16](width * hidden)
    var x16 = vtcm.alloc[Float16](rows * hidden)
    var logits = vtcm.alloc[Float32](rows * width)

    var mine = split_range(tid, width, NUM_COMPUTE_THREADS)
    var n_chunks = ceildiv(mine[1] - mine[0], _ROUTER_CHUNK_ROWS)

    @always_inline
    def score(logit: Float32) -> Float32:
        comptime if sqrt_softplus:
            return sqrt_softplus_fp32(logit)
        else:
            return _sigmoid(logit)

    @__allow_legacy_any_origin_fields
    def submit_chunk(
        c: Int,
    ) {imm tid, imm mine, imm router_w, imm w16, imm e0, imm hidden} -> UInt32:
        var r0 = mine[0] + c * _ROUTER_CHUNK_ROWS
        var n = min(_ROUTER_CHUNK_ROWS, mine[1] - r0)
        return DMAOps.submit_linear(
            UInt32(tid),
            router_w.unsafe_offset((e0 + r0) * hidden).unsafe_bitcast[UInt8](),
            UInt32(n * hidden * 2),
            w16.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
            True,
            0,
        )

    var h_x = INVALID_UDMA_HANDLE
    if tid == 0:
        h_x = DMAOps.submit_2d_unsafe(
            UInt32(0),
            x.unsafe_bitcast[UInt8](),
            x16.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
    var pending = StaticTuple[UInt32, _ROUTER_IN_FLIGHT]()
    var issued = 0
    while issued < min(n_chunks, _ROUTER_IN_FLIGHT):
        pending[issued] = submit_chunk(issued)
        issued += 1
    if tid == 0:
        _ = DMAOps.wait(h_x)
    sync_hvx_threads(UInt32(tid))
    var x_vecs = split_range(
        tid, rows * hidden // _F16_LANES, NUM_COMPUTE_THREADS
    )
    _widen_f16(x32, x16, x_vecs[0] * _F16_LANES, x_vecs[1] * _F16_LANES)
    sync_hvx_threads(UInt32(tid))

    for c in range(n_chunks):
        _ = DMAOps.wait(pending[c % _ROUTER_IN_FLIGHT])
        if issued < n_chunks:
            pending[issued % _ROUTER_IN_FLIGHT] = submit_chunk(issued)
            issued += 1
        var r0 = mine[0] + c * _ROUTER_CHUNK_ROWS
        var n = min(_ROUTER_CHUNK_ROWS, mine[1] - r0)
        for t in range(rows):
            var x_row = x32.unsafe_offset(t * hidden)
            if n == _ROUTER_CHUNK_ROWS:
                var dots = _router_dots[_ROUTER_CHUNK_ROWS](
                    x_row, w16.unsafe_offset(r0 * hidden), hidden
                )
                comptime for r in range(_ROUTER_CHUNK_ROWS):
                    logits.unsafe_offset(t * width + r0 + r)[] = score(dots[r])
            else:
                for j in range(r0, r0 + n):
                    logits.unsafe_offset(t * width + j)[] = score(
                        _router_dots[1](
                            x_row, w16.unsafe_offset(j * hidden), hidden
                        )[0]
                    )
    sync_hvx_threads(UInt32(tid))

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(0),
                logits.unsafe_bitcast[UInt8](),
                scores.unsafe_offset(e0).unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(width * 4),
                UInt32(E * 4),
                UInt32(width * 4),
                True,
                0,
            )
        )


@inline(.always)
def _bias_keys(
    keys: I32Ptr, scores: F32Ptr, bias: F32Ptr, begin: Int, end: Int
):
    """`keys[e]` = the order-preserving integer image of `scores[e] +
    bias[e]` (fp32 add, as before): integer compares order the keys like the
    floats, and HVX has native integer maximum and equality, which fp32 does
    not (the fp32 vector forms lower to per-lane scalar code). Eight elements
    at a time with the loads ahead of the stores, which may alias them."""
    comptime U = 8
    var e = begin
    while e + U <= end:
        var s = StaticTuple[Float32, U]()
        var b = StaticTuple[Float32, U]()
        comptime for j in range(U):
            s[j] = scores.unsafe_offset(e + j)[]
            b[j] = bias.unsafe_offset(e + j)[]
        comptime for j in range(U):
            var bits = bitcast[DType.int32](s[j] + b[j])
            keys.unsafe_offset(e + j)[] = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        e += U
    while e < end:
        var bits = bitcast[DType.int32](
            scores.unsafe_offset(e)[] + bias.unsafe_offset(e)[]
        )
        keys.unsafe_offset(e)[] = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        e += 1


@inline(.always)
def _first_max_index(keys: I32Ptr, n: Int) -> Int:
    """The smallest index holding the maximum of `keys[0:n]`: a vector
    maximum, then the first matching lane (`topk._topk_row`'s two phases)."""
    comptime W = HVX_VECTOR_SIZE // 4
    var aligned_n = (n // W) * W
    var acc = SIMD[DType.int32, W](min_or_neg_inf[DType.int32]())
    for i in range(0, aligned_n, W):
        acc = max(acc, keys.unsafe_load[width=W](i))
    var max_val = reduce_max(acc)[0]
    for i in range(aligned_n, n):
        max_val = max(max_val, keys.unsafe_load(i))
    for chunk_start in range(0, aligned_n, W):
        var eq = keys.unsafe_load[width=W](chunk_start).eq(max_val)
        if eq.reduce_or():
            var lanes = eq.select(
                iota[DType.int16, W](), SIMD[DType.int16, W](W)
            )
            return chunk_start + Int(lanes.reduce_min())
    for i in range(aligned_n, n):
        if keys.unsafe_load(i) == max_val:
            return i
    return 0


@always_inline
def _route_row[
    TOP_K: Int,
    scaling: Float32,
    keys_ready: Bool = False,
    guard_zero_sum: Bool = False,
    softmax: Bool = False,
](
    idx: I32Ptr,
    weight: F16Ptr,
    scores: F32Ptr,
    bias: F32Ptr,
    biased: F32Ptr,
    E: Int,
):
    """One row's `noaux_tc` routing, as `Glm53Router` computes it: the top
    `TOP_K` of `scores + bias` in descending order (ties to the smaller
    expert), then each selected expert's unbiased score over their fp32 sum,
    times `scaling`, in fp16. `biased` holds the order-preserving integer
    keys of the biased scores. The `TOP_K` experts are distinct, a NaN row
    included (a NaN sorts as the largest key and is excluded once picked),
    so no expert holds more rows than there are tokens (the down phase's
    accumulators). With `keys_ready` the caller has already written the keys.
    With `guard_zero_sum` a zero sum of the selected scores divides by 1, as
    the `sqrtsoftplus` router does. With `softmax` the scores are logits:
    the softmax is monotonic, so with a zero bias the top `TOP_K` of the
    logits are the reference's top `TOP_K` of the softmax over every expert,
    and a selected expert's softmax over the selected softmax sum is
    `exp(l - l_0)` over its sum, `l_0` the first pick (the reference's
    `+ 1e-20` cannot move a sum of at least one): no row normalization
    runs over all `E` experts."""
    var keys = biased.unsafe_bitcast[Int32]()
    comptime if not keys_ready:
        _bias_keys(keys, scores, bias, 0, E)
    var picked = StaticTuple[Float32, TOP_K]()
    comptime for k in range(TOP_K):
        var best_e = _first_max_index(keys, E)
        keys.unsafe_offset(best_e)[] = min_or_neg_inf[DType.int32]()
        idx.unsafe_offset(k)[] = Int32(best_e)
        picked[k] = scores.unsafe_offset(best_e)[]
    comptime if softmax:
        var top = picked[0]
        comptime for k in range(TOP_K):
            picked[k] = exp(picked[k] - top)
    var total = Float32(0)
    comptime for k in range(TOP_K):
        total += picked[k]
    comptime if guard_zero_sum:
        var denom = total if total > 0 else Float32(1)
        comptime for k in range(TOP_K):
            weight.unsafe_offset(k)[] = ((picked[k] / denom) * scaling).cast[
                DType.float16
            ]()
    else:
        comptime for k in range(TOP_K):
            weight.unsafe_offset(k)[] = ((picked[k] / total) * scaling).cast[
                DType.float16
            ]()


@inline(.never)
def _route_phase[
    num_cores: Int,
    TOP_K: Int,
    scaling: Float32,
    sqrt_softplus: Bool = False,
    softmax: Bool = False,
](
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    expert_in: F16Ptr,
    scores: F32Ptr,
    bias: F32Ptr,
    x: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """Phase 2: every core routes all `rows` rows and sorts the slots by
    expert in its own VTCM; core 0 writes the routing tables out, and the
    workers of every core gather the expert-order rows `expert_in[p] =
    x[token_expert_order[p] // TOP_K]`, one transfer per row, each waited,
    since a wait covers only its own transfer (see
    `gemma4_moe_route._burst_copy`). With `softmax` the scores are logits
    (`_route_row`). HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var total = rows * TOP_K

    var vtcm = VTCMAllocator()
    var sc = vtcm.alloc(_vtcm(rows * E * 4)).unsafe_bitcast[Float32]()
    var b = vtcm.alloc(_vtcm(E * 4)).unsafe_bitcast[Float32]()
    var biased = vtcm.alloc(NUM_COMPUTE_THREADS * _vtcm(E * 4))
    var idx = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[Int32]()
    var w = vtcm.alloc(_vtcm(total * 2)).unsafe_bitcast[Float16]()
    var restore = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    var teo = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    var esi = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
    var eid = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[Int32]()
    var cursor = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
    var usage = vtcm.alloc(_vtcm(2 * 4)).unsafe_bitcast[UInt32]()

    if tid == 0:
        var h_s = DMAOps.submit_linear_copy(
            UInt32(0),
            scores.unsafe_bitcast[UInt8](),
            rows * E * 4,
            sc.unsafe_bitcast[UInt8](),
            0,
        )
        var h_b = DMAOps.submit_linear_copy(
            UInt32(0),
            bias.unsafe_bitcast[UInt8](),
            E * 4,
            b.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_s)
        _ = DMAOps.wait(h_b)
    sync_hvx_threads(UInt32(tid))
    glm53_stamp(ST_RT_LOAD)

    var my_biased = biased.unsafe_offset(tid * _vtcm(E * 4)).unsafe_bitcast[
        Float32
    ]()
    if rows == 1:
        # A lone row's keys, the scalar part of its routing, are cut over the
        # threads; thread 0 then picks.
        var share = align_up(ceildiv(E, NUM_COMPUTE_THREADS), 8)
        var lo = min(tid * share, E)
        _bias_keys(
            biased.unsafe_bitcast[Int32](), sc, b, lo, min(lo + share, E)
        )
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            _route_row[TOP_K, scaling, True, sqrt_softplus, softmax](
                idx, w, sc, b, my_biased, E
            )
    else:
        for r in range(tid, rows, NUM_COMPUTE_THREADS):
            _route_row[TOP_K, scaling, False, sqrt_softplus, softmax](
                idx.unsafe_offset(r * TOP_K),
                w.unsafe_offset(r * TOP_K),
                sc.unsafe_offset(r * E),
                b,
                my_biased,
                E,
            )
    sync_hvx_threads(UInt32(tid))
    glm53_stamp(ST_RT_ROUTE)
    if tid == 0:
        if rows == 1:
            # One row's top-k experts are distinct: a rank per slot, and the
            # start indices written a vector at a time.
            _counting_sort_distinct[TOP_K](
                teo, esi, restore, eid, usage, cursor, idx, E
            )
        else:
            _counting_sort(teo, esi, restore, eid, usage, cursor, idx, total, E)
    sync_hvx_threads(UInt32(tid))
    glm53_stamp(ST_RT_SORT)

    if nsp_id == 0 and tid == 0:
        var h_idx = DMAOps.submit_linear_copy(
            UInt32(0),
            idx.unsafe_bitcast[UInt8](),
            total * 4,
            router_idx.unsafe_bitcast[UInt8](),
            0,
        )
        var h_w = DMAOps.submit_linear_copy(
            UInt32(0),
            w.unsafe_bitcast[UInt8](),
            total * 2,
            router_weight.unsafe_bitcast[UInt8](),
            0,
        )
        var h_teo = DMAOps.submit_linear_copy(
            UInt32(0),
            teo.unsafe_bitcast[UInt8](),
            total * 4,
            token_expert_order.unsafe_bitcast[UInt8](),
            0,
        )
        var h_restore = DMAOps.submit_linear_copy(
            UInt32(0),
            restore.unsafe_bitcast[UInt8](),
            total * 4,
            restore_token_order.unsafe_bitcast[UInt8](),
            0,
        )
        var h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            esi.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            expert_start_indices.unsafe_bitcast[UInt8](),
            0,
        )
        var h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            eid.unsafe_bitcast[UInt8](),
            E * 4,
            expert_ids.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_idx)
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_teo)
        _ = DMAOps.wait(h_restore)
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
    glm53_stamp(ST_RT_TABLES)

    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    for p in range(nsp_id + effective_num_cores * tid, total, workers):
        var t = Int(teo.unsafe_offset(p)[]) // TOP_K
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                x.unsafe_offset(t * hidden).unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                expert_in.unsafe_offset(p * hidden).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


@inline(.never)
def _combine_phase[
    num_cores: Int, TOP_K: Int
](
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    router_weight: F16Ptr,
    restore_token_order: U32Ptr,
    rows: Int,
    hidden: Int,
):
    """Phase 5: `output[t] = combine(t) + shared[t]` in fp16, the graph's
    add of `moe.combine`'s output and the shared expert. `combine(t)` is
    `sum_k w[t, k] * partials[restore[t * TOP_K + k]]` in slot order in fp32
    over the fp16 partials (in expert order), rounded to fp16:
    `_layer_phase2`'s arithmetic.

    Each core takes a contiguous run of column groups; thread 0 moves its
    columns of every row in and the result out by transfer, and the HVX
    threads split the rows in VTCM. The kernel neither loads from nor
    stores to DDR directly. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var groups = split_range(
        Int(npu_core_idx()), hidden // _SUM_LANES, effective_num_cores
    )
    var col0 = groups[0] * _SUM_LANES
    var cols = (groups[1] - groups[0]) * _SUM_LANES
    if cols <= 0:
        return
    var total = rows * TOP_K

    var vtcm = VTCMAllocator()
    var p_v = vtcm.alloc(_vtcm(total * cols * 2)).unsafe_bitcast[Float16]()
    var s_v = vtcm.alloc(_vtcm(rows * cols * 2)).unsafe_bitcast[Float16]()
    var o_v = vtcm.alloc(_vtcm(rows * cols * 2)).unsafe_bitcast[Float16]()
    var w_v = vtcm.alloc(_vtcm(total * 2)).unsafe_bitcast[Float16]()
    var r_v = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    if tid == 0:
        var h_p = DMAOps.submit_2d_unsafe(
            UInt32(0),
            partials.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            p_v.unsafe_bitcast[UInt8](),
            UInt32(total),
            UInt32(cols * 2),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
        var h_s = DMAOps.submit_2d_unsafe(
            UInt32(0),
            shared.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            s_v.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(cols * 2),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
        var h_w = DMAOps.submit_linear_copy(
            UInt32(0),
            router_weight.unsafe_bitcast[UInt8](),
            total * 2,
            w_v.unsafe_bitcast[UInt8](),
            0,
        )
        var h_r = DMAOps.submit_linear_copy(
            UInt32(0),
            restore_token_order.unsafe_bitcast[UInt8](),
            total * 4,
            r_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_p)
        _ = DMAOps.wait(h_s)
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_r)
    sync_hvx_threads(UInt32(tid))
    for t in range(tid, rows, NUM_COMPUTE_THREADS):
        for c in range(0, cols, _SUM_LANES):
            var routed = SIMD[DType.float32, _SUM_LANES](0)
            comptime for k in range(TOP_K):
                var slot = t * TOP_K + k
                routed = (
                    routed
                    + SIMD[DType.float32, _SUM_LANES](
                        Float32(w_v.unsafe_offset(slot)[])
                    )
                    * p_v.unsafe_offset(Int(r_v.unsafe_offset(slot)[]) * cols)
                    .unsafe_load[width=_SUM_LANES](c)
                    .cast[DType.float32]()
                )
            o_v.unsafe_offset(t * cols).unsafe_store[width=_SUM_LANES](
                c,
                routed.cast[DType.float16]()
                + s_v.unsafe_offset(t * cols).unsafe_load[width=_SUM_LANES](c),
            )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(0),
                o_v.unsafe_bitcast[UInt8](),
                output.unsafe_offset(col0).unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(cols * 2),
                UInt32(hidden * 2),
                UInt32(cols * 2),
                True,
                0,
            )
        )


@inline(.never)
def glm53_moe_decode_kernel[
    num_cores: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    router_resident: Bool = False,
    sqrt_softplus: Bool = False,
    softmax: Bool = False,
    swiglu_clamp: Bool = True,
    overlap_loads: Bool = False,
    static_inter: Int = 0,
    static_moe_dim: Int = 0,
    prefetch_code: Bool = False,
](
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    scores: F32Ptr,
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    expert_in: F16Ptr,
    gu_s: F16Ptr,
    gu_e: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    num_rows: Int,
    rows_per_pass: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    """Device entry point; see the module docstring. Every scratch is
    `num_rows` rows long except the routing tables, which each pass rewrites
    after the previous pass's last reader has passed a barrier.
    `@inline(.never)` on every phase is load-bearing, as in the fused FFN.
    With `router_resident` the layer kernel has streamed the router rows into
    VTCM (`_router_phase`) and the first pass reads them there; `router_w` is
    not read. A further pass (more rows than one pass holds) has no resident
    rows, so the parameter is for launches of a single pass. `sqrt_softplus`
    scores the experts with `sqrt(softplus)` instead of the sigmoid, and
    `softmax` with a softmax over all of them. With
    `swiglu_clamp` False the SwiGLU clamps nothing (`ffn_clamped_silu` at
    `limit` 0). `overlap_loads` overlaps loads with work that does not
    need them, with the same outputs: the router scores its rows as they
    land (`_router_phase_pipelined`; not with `router_resident` or
    `softmax`), and phases
    3 and 4 queue their small staging transfers ahead of their weight
    windows (their `stage_first`). `static_inter` and `static_moe_dim` are
    `inter` and `moe_dim` when known at compile time (0: not known); phase
    4 then skips the zero K tail of a padded down grid, with the same
    outputs. `prefetch_code` starts the program image into each core's L2 as
    the layer kernels do (`layer_common.prefetch_code_first` and `_rest`), for
    a launch of this kernel alone: each phase runs its code once, and a cold
    line costs a DDR round trip."""
    comptime assert not (
        sqrt_softplus and softmax
    ), "moe.glm53.decode: one router score"
    comptime act = get_ffn_activation[
        "silu", Float32(0.0), limit
    ] if swiglu_clamp else ffn_clamped_silu[Float32(0.0), _]
    var n_shared = 2 * _round_up(inter, _TILE_ROWS)
    var n_expert = 2 * _round_up(moe_dim, _TILE_ROWS)
    comptime if prefetch_code:
        if npu_thread_idx() == 0:
            _prefetch_code_box(0)
    var r0 = 0
    while r0 < num_rows:
        var rows = min(rows_per_pass, num_rows - r0)
        var total = rows * TOP_K
        var s0 = r0 * TOP_K
        comptime if overlap_loads and not router_resident and not softmax:
            _router_phase_pipelined[num_cores, sqrt_softplus](
                scores.unsafe_offset(r0 * E),
                x.unsafe_offset(r0 * hidden),
                router_w,
                rows,
                hidden,
                E,
            )
        else:
            _router_phase[num_cores, router_resident, sqrt_softplus, softmax](
                scores.unsafe_offset(r0 * E),
                x.unsafe_offset(r0 * hidden),
                router_w,
                rows,
                hidden,
                E,
            )
        glm53_stamp(ST_MOE_ROUTER)
        global_barrier[num_cores]()
        glm53_stamp(ST_BAR_MOE_ROUTER)
        comptime if prefetch_code:
            if r0 == 0:
                var tid = Int(npu_thread_idx())
                _prefetch_code_box(NPU_NUM_THREADS if tid == 0 else tid)
        _route_phase[num_cores, TOP_K, scaling, sqrt_softplus, softmax](
            router_idx.unsafe_offset(s0),
            router_weight.unsafe_offset(s0),
            expert_start_indices,
            expert_ids,
            restore_token_order.unsafe_offset(s0),
            token_expert_order.unsafe_offset(s0),
            expert_in.unsafe_offset(s0 * hidden),
            scores.unsafe_offset(r0 * E),
            bias,
            x.unsafe_offset(r0 * hidden),
            rows,
            hidden,
            E,
        )
        glm53_stamp(ST_MOE_ROUTE)
        global_barrier[num_cores]()
        glm53_stamp(ST_BAR_MOE_ROUTE)
        _layer_phase1[
            num_cores,
            FFN_W_MXFP8,
            FFN_W_MXFP4,
            True,
            stage_first=overlap_loads,
        ](
            gu_s.unsafe_offset(r0 * n_shared),
            gu_e.unsafe_offset(s0 * n_expert),
            x.unsafe_offset(r0 * hidden),
            expert_in.unsafe_offset(s0 * hidden),
            W_sg,
            W_eg,
            W_su,
            W_eu,
            expert_start_indices,
            expert_ids,
            E,
            hidden,
            n_shared,
            n_expert,
            rows,
            total,
        )
        glm53_stamp(ST_MOE_PHASE1)
        global_barrier[num_cores]()
        glm53_stamp(ST_BAR_MOE_PHASE1)
        _layer_phase2_experts[
            num_cores,
            1.0,
            1.0,
            act,
            act,
            FFN_W_MXFP8,
            FFN_W_MXFP4,
            stage_first=overlap_loads,
            static_inter=static_inter,
            static_moe_dim=static_moe_dim,
        ](
            shared.unsafe_offset(r0 * hidden),
            partials.unsafe_offset(s0 * hidden),
            gu_s.unsafe_offset(r0 * n_shared),
            gu_e.unsafe_offset(s0 * n_expert),
            W_sd,
            W_ed,
            expert_start_indices,
            expert_ids,
            E,
            hidden,
            inter,
            moe_dim,
            rows,
            total,
        )
        glm53_stamp(ST_MOE_PHASE2)
        global_barrier[num_cores]()
        glm53_stamp(ST_BAR_MOE_PHASE2)
        _combine_phase[num_cores, TOP_K](
            output.unsafe_offset(r0 * hidden),
            shared.unsafe_offset(r0 * hidden),
            partials.unsafe_offset(s0 * hidden),
            router_weight.unsafe_offset(s0),
            restore_token_order.unsafe_offset(s0),
            rows,
            hidden,
        )
        glm53_stamp(ST_MOE_COMBINE)
        r0 += rows
        comptime if overlap_loads and not router_resident:
            # The next pass's router writes VTCM by transfer on every thread,
            # and thread 0 can still be storing this combine output from it.
            var tid = Int(npu_thread_idx())
            if r0 < num_rows and tid < NUM_COMPUTE_THREADS:
                sync_hvx_threads(UInt32(tid))


def glm53_moe_decode[
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    sqrt_softplus: Bool = False,
    softmax: Bool = False,
    static_inter: Int = 0,
    static_moe_dim: Int = 0,
](
    ctx: DeviceContext,
    output: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    num_rows: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) raises:
    """Launches `glm53_moe_decode_kernel` over `num_cores` NSPs with its DDR
    scratch. `W_sg`/`W_su`/`W_sd` are the shared expert's packed MXFP8 gate,
    up and down grids (`inter` output rows for gate and up), `W_eg`/`W_eu`/
    `W_ed` the experts' packed MXFP4 stacks (`moe_dim` rows for gate and up).
    `sqrt_softplus` selects the `sqrtsoftplus` router score, `softmax` the
    softmax one.
    `static_inter` and `static_moe_dim` are the kernel's: `inter` and
    `moe_dim` when known at compile time, else 0.
    """
    if num_rows < 1:
        return
    if hidden % (2 * _F16_LANES) != 0 or hidden % _CHUNK_K != 0:
        raise Error(
            "moe.glm53.decode: hidden must be a multiple of ",
            max(2 * _F16_LANES, _CHUNK_K),
        )
    if hidden * 4 > 65535 or E * 4 > 65535:
        raise Error("moe.glm53.decode: a row exceeds one DMA descriptor")
    if (static_inter != 0 and static_inter != inter) or (
        static_moe_dim != 0 and static_moe_dim != moe_dim
    ):
        raise Error("moe.glm53.decode: static widths differ from the shapes")
    var rows_per_pass = glm53_moe_rows_per_pass(
        num_cores, E, TOP_K, hidden, inter, moe_dim
    )
    if rows_per_pass < 1:
        raise Error("moe.glm53.decode: one row does not fit a pass")
    var total = num_rows * TOP_K
    var n_shared = 2 * _round_up(inter, _TILE_ROWS)
    var n_expert = 2 * _round_up(moe_dim, _TILE_ROWS)
    var shared = ctx.enqueue_create_buffer[DType.float16](num_rows * hidden)
    var partials = ctx.enqueue_create_buffer[DType.float16](total * hidden)
    var scores = ctx.enqueue_create_buffer[DType.float32](num_rows * E)
    var router_idx = ctx.enqueue_create_buffer[DType.int32](total)
    var router_weight = ctx.enqueue_create_buffer[DType.float16](total)
    var esi = ctx.enqueue_create_buffer[DType.uint32](E + 1)
    var eid = ctx.enqueue_create_buffer[DType.int32](E)
    var restore = ctx.enqueue_create_buffer[DType.uint32](total)
    var teo = ctx.enqueue_create_buffer[DType.uint32](total)
    var expert_in = ctx.enqueue_create_buffer[DType.float16](total * hidden)
    var gu_s = ctx.enqueue_create_buffer[DType.float16](num_rows * n_shared)
    var gu_e = ctx.enqueue_create_buffer[DType.float16](total * n_expert)
    comptime kernel = glm53_moe_decode_kernel[
        num_cores,
        TOP_K,
        limit,
        scaling,
        False,
        sqrt_softplus,
        softmax,
        overlap_loads=True,
        static_inter=static_inter,
        static_moe_dim=static_moe_dim,
        prefetch_code=True,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        shared.unsafe_ptr().as_unsafe_any_origin(),
        partials.unsafe_ptr().as_unsafe_any_origin(),
        scores.unsafe_ptr().as_unsafe_any_origin(),
        router_idx.unsafe_ptr().as_unsafe_any_origin(),
        router_weight.unsafe_ptr().as_unsafe_any_origin(),
        esi.unsafe_ptr().as_unsafe_any_origin(),
        eid.unsafe_ptr().as_unsafe_any_origin(),
        restore.unsafe_ptr().as_unsafe_any_origin(),
        teo.unsafe_ptr().as_unsafe_any_origin(),
        expert_in.unsafe_ptr().as_unsafe_any_origin(),
        gu_s.unsafe_ptr().as_unsafe_any_origin(),
        gu_e.unsafe_ptr().as_unsafe_any_origin(),
        x,
        router_w,
        bias,
        W_sg,
        W_su,
        W_sd,
        W_eg,
        W_eu,
        W_ed,
        num_rows,
        rows_per_pass,
        E,
        hidden,
        inter,
        moe_dim,
    )
    _ = shared^
    _ = partials^
    _ = scores^
    _ = router_idx^
    _ = router_weight^
    _ = esi^
    _ = eid^
    _ = restore^
    _ = teo^
    _ = expert_in^
    _ = gu_s^
    _ = gu_e^


@always_inline
def _ptr[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


def moe_op_shapes(
    name: StaticString,
    shared_dim: Int,
    moe_dim: Int,
    output: Some[Tensor],
    x: Some[Tensor],
    gate_weight: Some[Tensor],
    bias: Some[Tensor],
    shared_gate: Some[Tensor],
    shared_up: Some[Tensor],
    shared_down: Some[Tensor],
    experts_gate: Some[Tensor],
    experts_up: Some[Tensor],
    experts_down: Some[Tensor],
) raises -> Tuple[Int, Int, Int]:
    """Checks the shapes of a MoE partial op's tensors (`Glm53MoeDecode`'s
    values) and returns `(rows, hidden, E)`."""
    var rows = Int(x.shape()[0].value())
    var hidden = Int(x.shape()[1].value())
    var E = Int(gate_weight.shape()[0].value())
    if Int(gate_weight.shape()[1].value()) != hidden:
        raise Error(name, ": gate_weight must be [E, hidden]")
    if Int(bias.shape()[0].value()) != E:
        raise Error(name, ": e_score_correction_bias must be [E]")
    if (
        Int(output.shape()[0].value()) != rows
        or Int(output.shape()[1].value()) != hidden
    ):
        raise Error(name, ": output must be [T, hidden]")
    comptime CB8 = _w_chunk_bytes[FFN_W_MXFP8]
    comptime CB4 = _w_chunk_bytes[FFN_W_MXFP4]
    var k_chunks = ceildiv(hidden, _CHUNK_K)
    var gu_s_bytes = ceildiv(shared_dim, _TILE_ROWS) * k_chunks * CB8
    var dn_s_bytes = (
        ceildiv(hidden, _TILE_ROWS) * ceildiv(shared_dim, _CHUNK_K) * CB8
    )
    var gu_e_bytes = ceildiv(moe_dim, _TILE_ROWS) * k_chunks * CB4
    var dn_e_bytes = (
        ceildiv(hidden, _TILE_ROWS) * ceildiv(moe_dim, _CHUNK_K) * CB4
    )
    if (
        Int(shared_gate.shape()[0].value())
        * Int(shared_gate.shape()[1].value())
        != gu_s_bytes
        or Int(shared_up.shape()[0].value()) * Int(shared_up.shape()[1].value())
        != gu_s_bytes
    ):
        raise Error(name, ": a shared gate or up grid's size is off")
    if (
        Int(shared_down.shape()[0].value())
        * Int(shared_down.shape()[1].value())
        != dn_s_bytes
    ):
        raise Error(name, ": the shared down grid's size is off")
    if (
        Int(experts_gate.shape()[0].value()) != E
        or Int(experts_up.shape()[0].value()) != E
        or Int(experts_down.shape()[0].value()) != E
    ):
        raise Error(name, ": every expert stack must hold E experts")
    if (
        Int(experts_gate.shape()[1].value())
        * Int(experts_gate.shape()[2].value())
        != gu_e_bytes
        or Int(experts_up.shape()[1].value())
        * Int(experts_up.shape()[2].value())
        != gu_e_bytes
    ):
        raise Error(name, ": an expert gate or up grid's size is off")
    if (
        Int(experts_down.shape()[1].value())
        * Int(experts_down.shape()[2].value())
        != dn_e_bytes
    ):
        raise Error(name, ": an expert down grid's size is off")
    return (rows, hidden, E)


@extensibility.register("moe.glm53.decode", DRAGONFLY)
struct Glm53MoeDecode:
    """One device's MoE partial for a decode step; see the module docstring.

    Output `output [T, hidden]` fp16, the routed sum plus the shared expert,
    before the allreduce. Values: `x [T, hidden]` fp16; the router's
    `gate_weight [E, hidden]` fp16 and `e_score_correction_bias [E]` fp32;
    the shared expert's packed MXFP8 `gate`, `up` and `down` grids (rank 2,
    `packed_linear_shape`); the experts' packed MXFP4 `gate`, `up` and
    `down` stacks (rank 3, `packed_expert_shape` per expert). Parameters:
    `top_k`, `shared_dim` and `moe_dim` (this device's intermediate widths
    of the shared expert and of each expert), `swiglu_limit`,
    `routed_scaling_factor`, `sqrt_softplus` (score the experts with
    `sqrt(softplus(logit))` instead of the sigmoid, and divide a zero sum of
    the selected scores by 1) and `softmax` (score them with a softmax over
    all of them, as Mistral Large 4 does: there `bias` must be all zeros,
    as the selection ranks the logits, `routed_scaling_factor` 1 and
    `swiglu_limit` 65504, which clamps no fp16 value).
    """

    @staticmethod
    def execute[
        top_k: Int,
        shared_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        sqrt_softplus: Bool = False,
        softmax: Bool = False,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        experts_gate: Some[Input & Tensor],
        experts_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "moe.glm53.decode"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            top_k > 0 and shared_dim > 0 and moe_dim > 0
        ), "moe.glm53.decode: top_k, shared_dim and moe_dim must be positive"
        comptime assert (
            swiglu_limit > 0
        ), "moe.glm53.decode: swiglu_limit must be positive"
        var shapes = moe_op_shapes(
            name,
            shared_dim,
            moe_dim,
            output,
            x,
            gate_weight,
            bias,
            shared_gate,
            shared_up,
            shared_down,
            experts_gate,
            experts_up,
            experts_down,
        )
        var rows = shapes[0]
        var hidden = shapes[1]
        var E = shapes[2]
        glm53_moe_decode[
            top_k,
            swiglu_limit,
            routed_scaling_factor,
            sqrt_softplus=sqrt_softplus,
            softmax=softmax,
            static_inter=shared_dim,
            static_moe_dim=moe_dim,
        ](
            ctx,
            _ptr[.float16, 2](output),
            _ptr[.float16, 2](x),
            _ptr[.float16, 2](gate_weight),
            _ptr[.float32, 1](bias),
            _ptr[.uint8, 2](shared_gate),
            _ptr[.uint8, 2](shared_up),
            _ptr[.uint8, 2](shared_down),
            _ptr[.uint8, 3](experts_gate),
            _ptr[.uint8, 3](experts_up),
            _ptr[.uint8, 3](experts_down),
            rows,
            E,
            hidden,
            shared_dim,
            moe_dim,
        )
