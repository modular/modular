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
"""A dense MLP over the packed grid as one launch: the shared MLP of the
fused Gemma4 MoE feed-forward side (`ffn_layer_gemv.mojo`).

`out = gelu(x @ Wg^T) * (x @ Wu^T * scale) @ Wd^T` for a few rows, with the
gate/up projection, the activation and the down projection in one dispatch:

```text
P1  row-tiles of the concatenated `[gate | up]` grid dealt across every
    HVX thread; each tile's 32 outputs for all `M` rows land in a DDR
    scratch `[M, 2 * leg]` (`leg = round32(inter)`).
    global barrier
P2  every core stages the scratch, builds `act[m] = gelu(gate[m]) *
    (up[m] * scale)` over the real `inter` columns (zero past them), then
    row-tiles of the down grid dealt across every HVX thread, a row loop
    inside each.
```

The kernel exists for the shard shapes `matmul.mxfp6`'s own fold declines:
Gemma4-26B-A4B's shared MLP at TP=4 is 528 rows per device, which is
neither a whole number of 32-row tiles (so gate and up could not be one
matmul) nor of 128-element chunks (so the activation could not fold into
the down projection), and the unfused chain costs four dispatches per
layer. Here the leg-padded grids are read as they are stored -- the pad
rows decode to zero -- and the activation is zeroed past `inter`, so the
down grid's filler columns contribute nothing.

Past `FFN_GEMV_ARM_MAX_ROWS` rows (prefill) the dispatch runs the HMX matmul for
each projection with the activation as its own launch between them.
"""

from std.math import align_up, ceildiv
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    _ACC_BYTES,
    _CHUNK_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _NUM_COMPUTE_THREADS,
    _TILE_ROWS,
    _gemv_accumulate,
    _submit_window,
    _window_chunks,
)
from ..matmul import matmul
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .ffn_gemv_arm import FFN_GEMV_ARM_MAX_ROWS, _gemv_arm_act_row

comptime _WIN_CHUNKS: Int = MXFP6_GEMV_WIN_CHUNKS
comptime _WIN_BYTES: Int = _WIN_CHUNKS * _CHUNK_BYTES


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


@inline(.always)
def _shared_gemv_vtcm_bytes(K: Int, rows: Int) -> Int:
    """Phase 1's scratch: B double buffers, the staged rows, accumulators."""
    var a_row_bytes = align_up(
        ceildiv(K, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES
        + rows * a_row_bytes
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
    )


@inline(.always)
def _shared_down_vtcm_bytes(hidden: Int, inter: Int, rows: Int) -> Int:
    """Phase 2's scratch: B double buffers, the staged `gate|up` rows, the
    activation rows, accumulators."""
    var leg = _round_up(inter, _TILE_ROWS)
    var gu_row_bytes = align_up(2 * leg * 2, HVX_VECTOR_SIZE)
    var act_row_bytes = align_up(
        ceildiv(inter, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES
        + rows * gu_row_bytes
        + HVX_VECTOR_SIZE
        + rows * act_row_bytes
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
    )


@inline(.always)
def ffn_shared_gemv_applies(M: Int, hidden: Int, inter: Int) -> Bool:
    """Whether this launch takes the fused GEMV kernel; see
    `ffn_gemv_arm_applies` for why the budgets are checked here."""
    if M < 1 or M > FFN_GEMV_ARM_MAX_ROWS:
        return False
    var leg = _round_up(inter, _TILE_ROWS)
    if hidden * 2 > Int(UINT16_MAX_U32) or 2 * leg * 2 > Int(UINT16_MAX_U32):
        return False
    if ceildiv(inter, _CHUNK_K) > _WIN_CHUNKS:
        return False
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    return (
        _shared_gemv_vtcm_bytes(hidden, FFN_GEMV_ARM_MAX_ROWS) <= budget
        and _shared_down_vtcm_bytes(hidden, inter, FFN_GEMV_ARM_MAX_ROWS)
        <= budget
    )


@inline(.never)
def _shared_gemv_rows[
    num_cores: Int
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
):
    """`C[M, N] = A[M, K] @ dequant(B).T` over the packed grid for a few
    rows: row-tiles dealt NSPs-first across every HVX thread, the window
    pipeline flat across a thread's tiles, a row loop per window. HVX
    threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var num_tiles = ceildiv(N, _TILE_ROWS)
    var wins_per_tile = ceildiv(chunks_per_tile, _WIN_CHUNKS)

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(M * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * M * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(thread_id * M * _ACC_BYTES)

    if thread_id == 0:
        var ha = DMAOps.submit_2d_unsafe(
            UInt32(0),
            A.unsafe_bitcast[UInt8](),
            a_vtcm,
            UInt32(M),
            UInt32(K * 2),
            UInt32(a_row_bytes),
            UInt32(K * 2),
            True,
            0,
        )
        _ = DMAOps.wait(ha)
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var a_row_elems = a_row_bytes // 2
        for m in range(M):
            for k in range(K, k_padded):
                a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()
    var a_row_pairs = a_row_bytes // 4

    var first_tile = nsp_id + effective_num_cores * thread_id
    var tile_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_tiles:
        return
    var my_tiles = ceildiv(num_tiles - first_tile, tile_stride)
    var total_wins = my_tiles * wins_per_tile

    var handle = _submit_window[_WIN_CHUNKS](
        thread_id,
        B.unsafe_offset(first_tile * tile_bytes),
        0,
        chunks_per_tile,
        bufs,
    )
    for wi in range(total_wins):
        var ti = wi // wins_per_tile
        var w = wi - ti * wins_per_tile
        var cur = bufs.unsafe_offset((wi & 1) * _WIN_BYTES)

        var next_handle: UInt32 = 0
        if wi + 1 < total_wins:
            var ti_n = (wi + 1) // wins_per_tile
            next_handle = _submit_window[_WIN_CHUNKS](
                thread_id,
                B.unsafe_offset((first_tile + ti_n * tile_stride) * tile_bytes),
                (wi + 1) - ti_n * wins_per_tile,
                chunks_per_tile,
                bufs.unsafe_offset((1 - (wi & 1)) * _WIN_BYTES),
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if w == 0:
            for m in range(M):
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ]().unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var nch = _window_chunks[_WIN_CHUNKS](w, chunks_per_tile)
        for m in range(M):
            _gemv_accumulate(
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ](),
                cur,
                a_pairs.unsafe_offset(m * a_row_pairs).unsafe_offset(
                    w * _WIN_CHUNKS * (_CHUNK_K // 2)
                ),
                nch,
            )

        if w + 1 == wins_per_tile:
            var col0 = (first_tile + ti * tile_stride) * _TILE_ROWS
            for m in range(M):
                var acc_slot = acc_thread_base.unsafe_offset(
                    m * _ACC_BYTES
                ).unsafe_bitcast[Float32]()
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var c_row = C.unsafe_offset(m * N + col0)
                if col0 + _TILE_ROWS <= N:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, rows.cast[.float16]()
                    )
                else:
                    for r in range(N - col0):
                        c_row.unsafe_offset(r)[] = rows[r].cast[.float16]()


@inline(.never)
def _shared_down_rows[
    num_cores: Int, gelu_scale: Float64, act: ffn_act_type = ffn_gelu_tanh
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int,
    hidden: Int,
    inter: Int,
):
    """Phase 2: the activation, then the down GEMV with a row loop per
    tile. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var leg = _round_up(inter, _TILE_ROWS)
    var gu_cols = 2 * leg
    var chunks_per_tile = ceildiv(inter, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var num_tiles = ceildiv(hidden, _TILE_ROWS)
    debug_assert(
        chunks_per_tile <= _WIN_CHUNKS,
        "ffn shared gemv: a down tile must fit one weight window",
    )

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var gu_row_bytes = align_up(gu_cols * 2, HVX_VECTOR_SIZE)
    var gu_vtcm = vtcm.alloc(M * gu_row_bytes + HVX_VECTOR_SIZE)
    var act_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var act_vtcm = vtcm.alloc(M * act_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * M * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(thread_id * M * _ACC_BYTES)

    if thread_id == 0:
        var h_gu = DMAOps.submit_2d_unsafe(
            UInt32(0),
            gu_scratch.unsafe_bitcast[UInt8](),
            gu_vtcm,
            UInt32(M),
            UInt32(gu_cols * 2),
            UInt32(gu_row_bytes),
            UInt32(gu_cols * 2),
            True,
            0,
        )
        _ = DMAOps.wait(h_gu)
        var gu_f16 = gu_vtcm.unsafe_bitcast[Float16]()
        var act_f16 = act_vtcm.unsafe_bitcast[Float16]()
        for m in range(M):
            _gemv_arm_act_row[gelu_scale, act](
                act_f16.unsafe_offset(m * (act_row_bytes // 2)),
                gu_f16.unsafe_offset(m * (gu_row_bytes // 2)),
                inter,
                leg,
                k_padded,
            )
    sync_hvx_threads(UInt32(thread_id))
    var act_pairs = act_vtcm.unsafe_bitcast[Int32]()
    var act_row_pairs = act_row_bytes // 4

    var first_tile = nsp_id + effective_num_cores * thread_id
    var tile_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_tiles:
        return
    var my_tiles = ceildiv(num_tiles - first_tile, tile_stride)

    var handle = DMAOps.submit_linear(
        UInt32(thread_id),
        W_down.unsafe_offset(first_tile * tile_bytes),
        UInt32(tile_bytes),
        bufs,
        True,
        0,
    )
    for ti in range(my_tiles):
        var cur = bufs.unsafe_offset((ti & 1) * _WIN_BYTES)
        var next_handle: UInt32 = 0
        if ti + 1 < my_tiles:
            next_handle = DMAOps.submit_linear(
                UInt32(thread_id),
                W_down.unsafe_offset(
                    (first_tile + (ti + 1) * tile_stride) * tile_bytes
                ),
                UInt32(tile_bytes),
                bufs.unsafe_offset((1 - (ti & 1)) * _WIN_BYTES),
                True,
                0,
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        var col0 = (first_tile + ti * tile_stride) * _TILE_ROWS
        for m in range(M):
            var acc_slot = acc_thread_base.unsafe_offset(
                m * _ACC_BYTES
            ).unsafe_bitcast[Float32]()
            acc_slot.unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
            _gemv_accumulate(
                acc_slot,
                cur,
                act_pairs.unsafe_offset(m * act_row_pairs),
                chunks_per_tile,
            )
            var halves = acc_slot.unsafe_load[width=_LANES](0).split()
            var rows = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
                SIMD[.float32, _HALF_LANES]
            ](halves[1])
            var c_row = C.unsafe_offset(m * hidden + col0)
            if col0 + _TILE_ROWS <= hidden:
                c_row.unsafe_store[width=_HALF_LANES](0, rows.cast[.float16]())
            else:
                for r in range(hidden - col0):
                    c_row.unsafe_offset(r)[] = rows[r].cast[.float16]()


@inline(.never)
def ffn_shared_gemv_kernel[
    num_cores: Int, gelu_scale: Float64, act: ffn_act_type = ffn_gelu_tanh
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    hidden: Int,
    inter: Int,
):
    """Device entry point; see the module docstring. `@inline(.never)` on
    each phase is load-bearing: fusing an HVX body into the enqueued
    closure hangs the dragonfly JIT."""
    var leg = _round_up(inter, _TILE_ROWS)
    _shared_gemv_rows[num_cores](gu_scratch, X, W_gate_up, M, hidden, 2 * leg)
    # Every core's `gate|up` rows must be in DDR before any core stages
    # them; every launched thread joins, the idle fifth thread included.
    global_barrier[num_cores]()
    _shared_down_rows[num_cores, gelu_scale, act](
        C, gu_scratch, W_down, M, hidden, inter
    )


@inline(.never)
def _shared_act_rows_kernel[
    num_cores: Int, gelu_scale: Float64, act: ffn_act_type = ffn_gelu_tanh
](
    prod: Pointer[Float16, MutUnsafeAnyOrigin],
    gu: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    inter: Int,
    leg: Int,
):
    """Prefill's activation: `prod[m, k] = gelu(gu[m, k]) * (gu[m, leg + k]
    * scale)`, `k < inter`, rows dealt across every HVX thread. Works on DDR
    pointers; `prod` rows are exactly `inter` wide, which
    `_gemv_arm_act_row` honours (`k_padded = inter`) as long as `inter`
    is at least one vector."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var first = nsp_id + effective_num_cores * thread_id
    var stride = effective_num_cores * _NUM_COMPUTE_THREADS
    for m in range(first, M, stride):
        _gemv_arm_act_row[gelu_scale, act](
            prod.unsafe_offset(m * inter),
            gu.unsafe_offset(m * 2 * leg),
            inter,
            leg,
            inter,
        )


def ffn_shared_gemv_dispatch[
    loss_scale_recip: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    act: ffn_act_type = ffn_gelu_tanh,
    gemv_max_rows: Int = FFN_GEMV_ARM_MAX_ROWS,
](
    ctx: DeviceContext,
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    hidden: Int,
    inter: Int,
) raises:
    """`C[M, hidden] = gelu(X @ Wg^T) * (X @ Wu^T / loss_scale_recip) @
    Wd^T` over the packed grids. `W_gate_up` is the concatenated
    `[gate | up]` grid at `2 * round32(inter)` rows, `W_down` the
    `[hidden, inter]` grid, `gu_scratch` an `[M, 2 * round32(inter)]` DDR
    buffer. Up to `gemv_max_rows` rows run the fused kernel; more run the
    HMX matmul per projection with the activation between.
    """
    if M < 1:
        raise Error("ffn_shared_gemv_dispatch: M must be positive")
    comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
    var leg = _round_up(inter, _TILE_ROWS)
    if M <= gemv_max_rows and ffn_shared_gemv_applies(M, hidden, inter):
        comptime npu_fn = ffn_shared_gemv_kernel[
            num_cores=num_cores, gelu_scale=gelu_scale, act=act
        ]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C,
            X,
            W_gate_up,
            W_down,
            gu_scratch,
            M,
            hidden,
            inter,
        )
        return

    if inter < 64:
        raise Error(
            (
                "ffn_shared_gemv_dispatch: the prefill activation needs inter"
                " >= 64, got "
            ),
            inter,
        )
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True, b_mxfp6=True](
        gu_scratch,
        X,
        W_gate_up.unsafe_bitcast[Float16](),
        Int32(M),
        Int32(hidden),
        Int32(2 * leg),
        ctx,
    )
    var prod = ctx.enqueue_create_buffer[.float16](M * inter)
    comptime act_fn = _shared_act_rows_kernel[
        num_cores=num_cores, gelu_scale=gelu_scale, act=act
    ]
    var act_compiled = ctx.compile_function[act_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        act_compiled,
        prod.unsafe_ptr().as_unsafe_any_origin(),
        gu_scratch,
        M,
        inter,
        leg,
    )
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True, b_mxfp6=True](
        C,
        prod.unsafe_ptr().as_unsafe_any_origin(),
        W_down.unsafe_bitcast[Float16](),
        Int32(M),
        Int32(inter),
        Int32(hidden),
        ctx,
    )
    _ = prod^
