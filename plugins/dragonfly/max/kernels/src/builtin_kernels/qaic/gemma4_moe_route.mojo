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
"""A Gemma4 MoE layer's post-attention norms and its routing as one launch,
the first half of the fused route+FFN and whole-layer ops.

Between the attention allreduce and the feed-forward side the unfused graph
runs twelve dispatches per layer, every one over a few kilobytes at decode:

```text
hidden    = residual + rms_norm(attn, gamma_post_attn)
mlp_in    = rms_norm(hidden, gamma_pre_ffn)
expert_x  = rms_norm(hidden, gamma_pre_expert)
router_in = rms_norm(hidden, 1) * router_scale * root      root = hidden^-0.5
scores    = router_in @ W_router^T                         [rows, E] fp16
probs     = softmax(scores); (vals, idx) = top_k(probs, K)
weight    = vals / sum(vals) * per_expert_scale[idx]
tables    = create_indices(idx)                            counting sort
expert_in = expert_x[token_expert_order // K]              expert order
```

`gemma4_moe_route_dispatch` runs them as five phases of one kernel, separated by
cross-core barriers: the row-local norms (rows across cores and threads), the
router GEMV (output rows across cores and threads, every token's row staged per
core), the per-row softmax / top-k / renormalization, the counting sort on one
thread, and the expert-order gather of the pre-expert-normed rows. The softmax
reproduces the softmax kernel's own choice of row-per-thread or
row-split-across-threads from the core's row count, since the two round their
partial sums differently.

Every step runs the unfused ops' own device code -- `RMSNorm2Pass`, the
fp16 GEMV's multiply-accumulate and reduction, `Softmax3Pass`, `_topk_row`,
`RowReduce`, the counting sort -- in the same order, so the outputs are
bit-identical to the unfused graph (`test_gemma4_moe_route.mojo`). Past
`ROUTE_GEMV_MAX_ROWS` rows the router GEMV is the HMX matmul the unfused
graph runs at prefill, between the norm kernel and the routing kernel.
"""

from std.math import align_up, ceildiv, iota, max
from std.sys import align_of, masked_load, size_of, simd_width_of
from std.utils import StaticTuple
from std.utils.numerics import min_or_neg_inf
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .matmul import matmul
from .matmul.adapter import _GEMV_BATCH_M_MAX
from .softmax.exp import pred
from .rms_norm import NUM_COMPUTE_THREADS, RMSNorm2Pass
from .softmax.only_softmax import Softmax3Pass, get_unroll_factor
from .softmax.reduce import reduce, reduce_add, reduce_max
from .topk import _core_row_range, _topk_row
from .utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    fmac_sf_hf,
    global_barrier,
)
from qaic_max.dma import DMAOps, DMAPointer

# Rows the in-kernel router GEMV serves. Bound to the fp16 batched-GEMV band
# `mo.matmul` routes small M through: up to it the unfused graph's router is
# that GEMV, whose per-row arithmetic this kernel reproduces, and past it the
# graph's router is the HMX matmul, which the dispatch then runs itself.
comptime ROUTE_GEMV_MAX_ROWS: Int = _GEMV_BATCH_M_MAX
comptime _VEC_W: Int = 64


# ===----------------------------------------------------------------------=== #
# Phase A: the row-local norms.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _route_norm_rows[
    dtype: DType, //, multiply_before_cast: Bool
](
    hid_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expx_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rin_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    res_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    tmp_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_ffn: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_exp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_one: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    r_scale: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    root: Scalar[dtype=dtype],
    rows: Int,
    length: Int,
    thread_id: UInt32,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
):
    """This thread's rows of one tile. Threads diverge by returning out of
    this inlined frame, never around a callee."""
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return
    var rows_per_thread = ceildiv(rows, Int(NUM_COMPUTE_THREADS))
    var start_row = Int(thread_id) * rows_per_thread
    if start_row >= rows:
        return
    var end_row = min(start_row + rows_per_thread, rows)

    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast
    ]
    var k_post = Norm(length, eps_post, 0)
    var k_ffn = Norm(length, eps_ffn, 0)
    var k_exp = Norm(length, eps_exp, 0)
    var k_gate = Norm(length, eps_gate, 0)
    var root_v = SIMD[dtype, _VEC_W](root)
    var n_vec = length // _VEC_W

    for i in range(start_row, end_row):
        var off = i * length
        var attn_row = attn_vtcm.unsafe_offset(off)
        var hid_row = hid_vtcm.unsafe_offset(off)
        # The compiler's fused residual add: norm, rounded, plus the residual.
        var inv_a = k_post.pass1(attn_row)
        k_post.pass2_epilogue[add=True, scale=False](
            hid_row, attn_row, g_post, inv_a, res_vtcm.unsafe_offset(off)
        )
        var inv_h = k_ffn.pass1(hid_row)
        k_ffn.pass2(mlp_vtcm.unsafe_offset(off), hid_row, g_ffn, inv_h)
        var inv_e = k_exp.pass1(hid_row)
        k_exp.pass2(expx_vtcm.unsafe_offset(off), hid_row, g_exp, inv_e)
        # The gate's weightless norm, then the two fp16 multiplies the graph
        # emits: by the learned scale, then by the fp16 `hidden ** -0.5`.
        var inv_g = k_gate.pass1(hid_row)
        var rin_row = rin_vtcm.unsafe_offset(off)
        k_gate.pass2(tmp_vtcm.unsafe_offset(off), hid_row, g_one, inv_g)
        for v in range(n_vec):
            var x = tmp_vtcm.unsafe_offset(off).unsafe_load[width=_VEC_W](
                v * _VEC_W
            )
            var s = r_scale.unsafe_load[width=_VEC_W](v * _VEC_W)
            rin_row.unsafe_store[width=_VEC_W](v * _VEC_W, (x * s) * root_v)
        for k in range(n_vec * _VEC_W, length):
            rin_row.unsafe_offset(k)[] = (
                tmp_vtcm.unsafe_offset(off + k)[] * r_scale.unsafe_offset(k)[]
            ) * root


@inline(.never)
def _route_phase_norms[
    dtype: DType, //, num_cores: Int, multiply_before_cast: Bool
](
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_x: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_scale: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    root: Scalar[dtype=dtype],
    num_rows: Int,
    length: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
):
    """Rows across cores, tiles of rows per core, threads across a tile's
    rows; thread 0 drives the DMAs. HVX threads only."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return
    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, num_cores
    )
    if rows_this_core <= 0:
        return
    var row_bytes = length * elem_size

    var vtcm = VTCMAllocator[Scalar[dtype]]()
    comptime NUM_TILE_REGIONS = 7
    var g_post = vtcm.alloc(length)
    var g_ffn = vtcm.alloc(length)
    var g_exp = vtcm.alloc(length)
    var g_one = vtcm.alloc(length)
    var r_scale = vtcm.alloc(length)
    var region_stride = (
        vtcm.remaining() // NUM_TILE_REGIONS // HVX_VECTOR_SIZE
    ) * (HVX_VECTOR_SIZE // elem_size)
    assert region_stride >= length, "gemma4 moe route: row too wide for VTCM"
    var rows_per_tile = min(region_stride // length, rows_this_core)
    var base = vtcm.alloc(NUM_TILE_REGIONS * region_stride)
    var attn_vtcm = base
    var res_vtcm = base.unsafe_offset(region_stride)
    var hid_vtcm = base.unsafe_offset(2 * region_stride)
    var mlp_vtcm = base.unsafe_offset(3 * region_stride)
    var expx_vtcm = base.unsafe_offset(4 * region_stride)
    var rin_vtcm = base.unsafe_offset(5 * region_stride)
    var tmp_vtcm = base.unsafe_offset(6 * region_stride)

    if thread_id == 0:
        var h1 = DMAOps.submit_linear(
            0,
            gamma_post.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_post.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h2 = DMAOps.submit_linear(
            0,
            gamma_ffn.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_ffn.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h3 = DMAOps.submit_linear(
            0,
            gamma_exp.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_exp.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h4 = DMAOps.submit_linear(
            0,
            router_scale.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            r_scale.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        for k in range(length):
            g_one.unsafe_offset(k)[] = 1
        _ = DMAOps.wait(h1)
        _ = DMAOps.wait(h2)
        _ = DMAOps.wait(h3)
        _ = DMAOps.wait(h4)
    sync_hvx_threads(thread_id)

    var num_tiles = ceildiv(rows_this_core, rows_per_tile)
    for tile in range(num_tiles):
        var tile_start = start_row + tile * rows_per_tile
        var tile_rows = min(
            rows_per_tile, start_row + rows_this_core - tile_start
        )
        var tile_bytes = UInt32(tile_rows * row_bytes)
        var ddr_off = tile_start * length
        if thread_id == 0:
            var ha = DMAOps.submit_linear(
                0,
                attn.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                tile_bytes,
                attn_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            var hr = DMAOps.submit_linear(
                0,
                residual.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                tile_bytes,
                res_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(ha)
            _ = DMAOps.wait(hr)
        sync_hvx_threads(thread_id)
        _route_norm_rows[multiply_before_cast=multiply_before_cast](
            hid_vtcm,
            mlp_vtcm,
            expx_vtcm,
            rin_vtcm,
            attn_vtcm,
            res_vtcm,
            tmp_vtcm,
            g_post,
            g_ffn,
            g_exp,
            g_one,
            r_scale,
            root,
            tile_rows,
            length,
            thread_id,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )
        sync_hvx_threads(thread_id)
        if thread_id == 0:
            var o1 = DMAOps.submit_linear(
                0,
                hid_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                residual_out.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            var o2 = DMAOps.submit_linear(
                0,
                mlp_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                mlp_in.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            var o3 = DMAOps.submit_linear(
                0,
                expx_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                expert_x.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            var o4 = DMAOps.submit_linear(
                0,
                rin_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                router_in.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            _ = DMAOps.wait(o1)
            _ = DMAOps.wait(o2)
            _ = DMAOps.wait(o3)
            _ = DMAOps.wait(o4)
        sync_hvx_threads(thread_id)


# ===----------------------------------------------------------------------=== #
# Phase B: the router GEMV, output rows across cores and threads.
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _route_gemv_rows(
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    a_vtcm: Pointer[Float16, MutUnsafeAnyOrigin],
    w_vtcm: Pointer[Float16, MutUnsafeAnyOrigin],
    num_rows: Int,
    a_row_elems: Int,
    K: Int,
    E: Int,
    n0: Int,
    n_count: Int,
):
    """`scores[m, n0 + j] = a[m] . w[j]` for every staged row `m` and this
    thread's `n_count` weight rows, the fp16 GEMV's own multiply-accumulate
    and reduction so each score equals `gemv_kernel`'s to the bit."""
    var k_vecs = K // _VEC_W
    for j in range(n_count):
        var w_row = w_vtcm.unsafe_offset(j * K)
        for m in range(num_rows):
            var a_row = a_vtcm.unsafe_offset(m * a_row_elems)
            var acc = SIMD[.float32, _VEC_W](0)
            for k_vec in range(k_vecs):
                var k_off = k_vec * _VEC_W
                acc = fmac_sf_hf[.float16, _VEC_W](
                    acc,
                    a_row.unsafe_load[width=_VEC_W](k_off),
                    w_row.unsafe_load[width=_VEC_W](k_off),
                )
            scores.unsafe_offset(m * E + n0 + j)[] = reduce_add(acc)[0].cast[
                .float16
            ]()


@inline(.never)
def _route_phase_gemv[
    num_cores: Int
](
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: DMAPointer[Float16, _],
    num_rows: Int,
    K: Int,
    E: Int,
):
    """Every core stages all `num_rows` router inputs, then each HVX thread
    owns a contiguous slice of the `E` weight rows, as `gemv_impl` deals
    them. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    debug_assert(
        K % _VEC_W == 0, "gemma4 moe route: K must be a vector multiple"
    )

    var vtcm = VTCMAllocator()
    var a_row_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(num_rows * a_row_bytes)
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, NUM_COMPUTE_THREADS)
    var w_vtcm = vtcm.alloc(
        NUM_COMPUTE_THREADS * align_up(rows_per_thread * K * 2, HVX_VECTOR_SIZE)
    )
    var my_w = w_vtcm.unsafe_offset(
        thread_id * align_up(rows_per_thread * K * 2, HVX_VECTOR_SIZE)
    )

    if thread_id == 0:
        var ha = DMAOps.submit_2d_unsafe(
            0,
            router_in.unsafe_bitcast[UInt8](),
            a_vtcm,
            UInt32(num_rows),
            UInt32(K * 2),
            UInt32(a_row_bytes),
            UInt32(K * 2),
            True,
            0,
        )
        _ = DMAOps.wait(ha)
    sync_hvx_threads(UInt32(thread_id))

    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, E)
    var t_start = nsp_start + thread_id * rows_per_thread
    var t_end = min(t_start + rows_per_thread, nsp_end)
    var n_count = t_end - t_start
    if n_count <= 0:
        return
    var hw = DMAOps.submit_linear(
        UInt32(thread_id),
        router_w.unsafe_offset(t_start * K).unsafe_bitcast[UInt8](),
        UInt32(n_count * K * 2),
        my_w,
        True,
        0,
    )
    _ = DMAOps.wait(hw)
    _route_gemv_rows(
        scores,
        a_vtcm.unsafe_bitcast[Float16](),
        my_w.unsafe_bitcast[Float16](),
        num_rows,
        a_row_bytes // 2,
        K,
        E,
        t_start,
        n_count,
    )


@inline(.always)
def _route_norm_hidden[
    dtype: DType, //, multiply_before_cast: Bool
](
    thread_id: Int,
    hid: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    res: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    eps_post: Float32,
):
    """Thread 0's part of `_route_norm_rows` for one row: the residual add
    the other three norms read."""
    if thread_id != 0:
        return
    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast
    ]
    var k_post = Norm(length, eps_post, 0)
    var inv_a = k_post.pass1(attn)
    k_post.pass2_epilogue[add=True, scale=False](hid, attn, g_post, inv_a, res)


@inline(.always)
def _route_norm_of_hidden[
    dtype: DType, //, multiply_before_cast: Bool
](
    thread_id: Int,
    role: Int,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hid: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    eps: Float32,
):
    """Thread `role`'s part of `_route_norm_rows` for one row: one gamma
    norm of the hidden row."""
    if thread_id != role:
        return
    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast
    ]
    var k = Norm(length, eps, 0)
    var inv = k.pass1(hid)
    k.pass2(dst, hid, gamma, inv)


@inline(.always)
def _route_norm_router_in[
    dtype: DType, //, multiply_before_cast: Bool
](
    thread_id: Int,
    role: Int,
    rin: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    tmp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hid: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_one: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    r_scale: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    root: Scalar[dtype],
    length: Int,
    eps_gate: Float32,
):
    """Thread `role`'s part of `_route_norm_rows` for one row: the router
    input."""
    if thread_id != role:
        return
    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast
    ]
    var k_gate = Norm(length, eps_gate, 0)
    var root_v = SIMD[dtype, _VEC_W](root)
    var n_vec = length // _VEC_W
    var inv_g = k_gate.pass1(hid)
    k_gate.pass2(tmp, hid, g_one, inv_g)
    for v in range(n_vec):
        var x = tmp.unsafe_load[width=_VEC_W](v * _VEC_W)
        var s = r_scale.unsafe_load[width=_VEC_W](v * _VEC_W)
        rin.unsafe_store[width=_VEC_W](v * _VEC_W, (x * s) * root_v)
    for k in range(n_vec * _VEC_W, length):
        rin.unsafe_offset(k)[] = (
            tmp.unsafe_offset(k)[] * r_scale.unsafe_offset(k)[]
        ) * root


@always_inline
def _copy_row(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    length: Int,
):
    var n_vec = length // _VEC_W
    for v in range(n_vec):
        dst.unsafe_store[width=_VEC_W](
            v * _VEC_W, src.unsafe_load[width=_VEC_W](v * _VEC_W)
        )
    for k in range(n_vec * _VEC_W, length):
        dst.unsafe_offset(k)[] = src.unsafe_offset(k)[]


@always_inline
def _front_weights(
    router_w: DMAPointer[Float16, _],
    length: Int,
    E: Int,
    num_cores: Int,
    nsp_id: Int,
    thread_id: Int,
    early: UInt32,
) -> UInt32:
    """Issues `_route_phase_front_one_row`'s router weight rows for this
    thread into its slot of the front's VTCM, unless `early` is a transfer
    `route_front_issue_weights` already made; 0 when the thread has no
    rows."""
    if early != INVALID_UDMA_HANDLE:
        return early
    var row_bytes = length * 2
    var rows_per_nsp = ceildiv(E, num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, NUM_COMPUTE_THREADS)
    var w_thread_bytes = align_up(rows_per_thread * row_bytes, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    _ = vtcm.alloc(12 * align_up(row_bytes, HVX_VECTOR_SIZE))
    var my_w = vtcm.alloc(NUM_COMPUTE_THREADS * w_thread_bytes).unsafe_offset(
        thread_id * w_thread_bytes
    )
    var nsp_start = nsp_id * rows_per_nsp
    var t_start = nsp_start + thread_id * rows_per_thread
    var n_count = max(
        min(t_start + rows_per_thread, min(nsp_start + rows_per_nsp, E))
        - t_start,
        0,
    )
    if n_count == 0:
        return 0
    return DMAOps.submit_linear(
        UInt32(thread_id),
        router_w.unsafe_offset(t_start * length).unsafe_bitcast[UInt8](),
        UInt32(n_count * row_bytes),
        my_w,
        True,
        0,
    )


@inline(.always)
def route_front_issue_weights[
    num_cores: Int
](router_w: DMAPointer[Float16, _], length: Int, E: Int,) -> UInt32:
    """Issues this thread's router weight rows for the one-row front ahead
    of the front, to pass to it as `early_w`; `INVALID_UDMA_HANDLE` off the
    HVX threads. The rows need nothing the front computes, so they can
    stream in before it."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return INVALID_UDMA_HANDLE
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    return _front_weights(
        router_w,
        length,
        E,
        effective_num_cores,
        Int(npu_core_idx()),
        thread_id,
        INVALID_UDMA_HANDLE,
    )


@always_inline
def route_front_vtcm_bytes(length: Int, E: Int, num_cores: Int) -> Int:
    """Returns what `_route_phase_front_one_row` allocates over `num_cores`
    cores: its twelve rows and every thread's router weight rows."""
    var row_bytes = length * 2
    var rows_per_thread = ceildiv(ceildiv(E, num_cores), NUM_COMPUTE_THREADS)
    return 12 * align_up(
        row_bytes, HVX_VECTOR_SIZE
    ) + NUM_COMPUTE_THREADS * align_up(
        rows_per_thread * row_bytes, HVX_VECTOR_SIZE
    )


@inline(.never)
def _route_phase_front_one_row[
    num_cores: Int, multiply_before_cast: Bool
](
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: DMAPointer[Float16, _],
    root: Float16,
    length: Int,
    E: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    early_w: UInt32 = INVALID_UDMA_HANDLE,
):
    """The norms and the router GEMV of a single row as one phase.

    For one row `_route_phase_norms` runs on core 0's thread 0 behind ten
    waited transfers, and `_route_phase_gemv` then reloads the router input
    on every core after a barrier; a transfer's submit alone costs about as
    much as reading a whole row with vector loads. Here every core's four
    threads copy the six input rows into VTCM (a norm reading DDR directly
    runs several times slower), then the core normalizes the row itself
    with the same `_route_norm_rows` arithmetic, the three norms of the
    hidden row on three threads, while its router weight rows stream in;
    core 0 writes the normalized rows out with vector stores and every
    core computes its scores. A valid `early_w` is this thread's weight
    transfer, already issued by `route_front_issue_weights`. HVX threads
    only.
    """
    comptime assert NUM_COMPUTE_THREADS >= 4, "the norms take four threads"
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    debug_assert(
        length % _VEC_W == 0, "gemma4 moe route: K must be a vector multiple"
    )
    var row_bytes = length * 2
    var row_alloc = align_up(row_bytes, HVX_VECTOR_SIZE)
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, NUM_COMPUTE_THREADS)
    var w_thread_bytes = align_up(rows_per_thread * row_bytes, HVX_VECTOR_SIZE)

    var vtcm = VTCMAllocator()
    var rows = vtcm.alloc(12 * row_alloc)
    var w_vtcm = vtcm.alloc(NUM_COMPUTE_THREADS * w_thread_bytes)
    var my_w = w_vtcm.unsafe_offset(thread_id * w_thread_bytes)

    @__allow_legacy_any_origin_fields
    def row(
        i: Int,
    ) {imm rows, imm row_alloc} -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return rows.unsafe_offset(i * row_alloc).unsafe_bitcast[Float16]()

    var g_one = row(0)
    var hid_v = row(1)
    var mlp_v = row(2)
    var expx_v = row(3)
    var rin_v = row(4)
    var tmp_v = row(5)
    var attn_v = row(6)
    var res_v = row(7)
    var gp_v = row(8)
    var gf_v = row(9)
    var ge_v = row(10)
    var rs_v = row(11)

    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, E)
    var t_start = nsp_start + thread_id * rows_per_thread
    var n_count = max(min(t_start + rows_per_thread, nsp_end) - t_start, 0)
    var hw = _front_weights(
        router_w,
        length,
        E,
        effective_num_cores,
        nsp_id,
        thread_id,
        early_w,
    )

    # The six rows are dealt round robin over the HVX threads; the last
    # thread, which holds at most one, also fills the gate's unit gamma.
    var srcs = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 6](
        attn, residual, gamma_post, gamma_ffn, gamma_exp, router_scale
    )
    var dsts = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 6](
        attn_v, res_v, gp_v, gf_v, ge_v, rs_v
    )
    for r in range(thread_id, 6, NUM_COMPUTE_THREADS):
        _copy_row(dsts[r], srcs[r], length)
    if thread_id == 3:
        var one_v = SIMD[DType.float16, _VEC_W](1)
        for k in range(0, length, _VEC_W):
            g_one.unsafe_store[width=_VEC_W](k, one_v)
    sync_hvx_threads(UInt32(thread_id))
    _route_norm_hidden[multiply_before_cast=multiply_before_cast](
        thread_id, hid_v, attn_v, res_v, gp_v, length, eps_post
    )
    sync_hvx_threads(UInt32(thread_id))
    _route_norm_of_hidden[multiply_before_cast=multiply_before_cast](
        thread_id, 1, mlp_v, hid_v, gf_v, length, eps_ffn
    )
    _route_norm_of_hidden[multiply_before_cast=multiply_before_cast](
        thread_id, 2, expx_v, hid_v, ge_v, length, eps_exp
    )
    _route_norm_router_in[multiply_before_cast=multiply_before_cast](
        thread_id,
        3,
        rin_v,
        tmp_v,
        hid_v,
        g_one,
        rs_v,
        root,
        length,
        eps_gate,
    )
    sync_hvx_threads(UInt32(thread_id))
    if nsp_id == 0 and thread_id < 4:
        var outs = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 4](
            residual_out, mlp_in, expert_x, router_in
        )
        var vals = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 4](
            hid_v, mlp_v, expx_v, rin_v
        )
        _copy_row(outs[thread_id], vals[thread_id], length)
    if n_count > 0:
        _ = DMAOps.wait(hw)
        _route_gemv_rows(
            scores,
            rin_v,
            my_w.unsafe_bitcast[Float16](),
            1,
            length,
            length,
            E,
            t_start,
            n_count,
        )


# ===----------------------------------------------------------------------=== #
# Phase C: softmax, top-k, renormalization, per row.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _route_softmax_row[
    E: Int
](
    probs: Pointer[Float16, MutUnsafeAnyOrigin],
    row: Pointer[Float16, MutUnsafeAnyOrigin],
    rows_this_core: Int,
):
    """`softmax_impl`'s per-row arithmetic (`softmax/softmax.mojo`): a core
    holding more rows than it has HVX threads runs each row whole on one
    thread; otherwise the row is cut into one chunk per thread and the
    partial maxima and sums are combined in thread order. Which one ran is
    a function of the core's row count alone, so the same rule reproduces
    the same rounding here."""
    comptime unroll = get_unroll_factor[DType.float16]()
    comptime nelts = simd_width_of[
        DType.float16, target=default_qaic_accelerator()
    ]()
    if rows_this_core > NUM_COMPUTE_THREADS:
        var sm = Softmax3Pass[DType.float16, unroll](E)
        sm(probs, row)
        return
    comptime chunk = ceildiv(E, NUM_COMPUTE_THREADS)
    var maxes = StaticTuple[SIMD[DType.float16, nelts], NUM_COMPUTE_THREADS]()
    var sums = StaticTuple[SIMD[DType.float16, nelts], NUM_COMPUTE_THREADS]()
    comptime for t in range(NUM_COMPUTE_THREADS):
        comptime start = t * chunk
        comptime end = min(start + chunk, E)
        comptime size = end - start
        comptime has_work = size > 0
        var sm = Softmax3Pass[DType.float16, unroll, partial=True](
            size if has_work else 1
        )
        maxes[t] = SIMD[DType.float16, nelts](min_or_neg_inf[DType.float16]())
        comptime if has_work:
            maxes[t] = sm.pass1(row.unsafe_offset(start))
    var combined_max = maxes[0]
    comptime for t in range(1, NUM_COMPUTE_THREADS):
        combined_max = max(combined_max, maxes[t])
    var global_max_vec = SIMD[DType.float16, nelts](reduce_max(combined_max))
    comptime for t in range(NUM_COMPUTE_THREADS):
        comptime start = t * chunk
        comptime end = min(start + chunk, E)
        comptime size = end - start
        comptime has_work = size > 0
        var sm = Softmax3Pass[DType.float16, unroll, partial=True](
            size if has_work else 1
        )
        sums[t] = SIMD[DType.float16, nelts](0)
        comptime if has_work:
            sums[t] = sm.pass2(
                probs.unsafe_offset(start),
                row.unsafe_offset(start),
                global_max_vec,
            )
    var combined_sum = sums[0]
    comptime for t in range(1, NUM_COMPUTE_THREADS):
        combined_sum += sums[t]
    var global_sum = reduce_add(combined_sum)[0]
    comptime for t in range(NUM_COMPUTE_THREADS):
        comptime start = t * chunk
        comptime end = min(start + chunk, E)
        comptime size = end - start
        comptime has_work = size > 0
        var sm = Softmax3Pass[DType.float16, unroll, partial=True](
            size if has_work else 1
        )
        comptime if has_work:
            if global_sum != Float16(0):
                sm.pass3(probs.unsafe_offset(start), global_sum)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _route_topk_sum[
    TOP_K: Int
](vals: Pointer[Float16, MutUnsafeAnyOrigin]) -> Float16:
    """`mo.reduce.add` over one `[TOP_K]` row (`RowReduce.reduce_row` with
    `float32` accumulation): for a row under one vector that is one masked
    load, the cast, and the rotate-based horizontal sum, written out here
    so the same arithmetic runs without the struct call."""
    comptime width = simd_width_of[
        DType.float16, target=default_qaic_accelerator()
    ]()
    comptime assert TOP_K <= width, "the top-k row must fit one vector"
    var vec = masked_load[
        dtype=DType.float16, size=width, alignment=align_of[DType.float16]()
    ](
        addr=vals,
        mask=pred[width](TOP_K),
        passthrough=SIMD[DType.float16, width](0),
    ).cast[
        .float32
    ]()
    return reduce[SIMD.__add__](vec)[0].cast[.float16]()


@inline(.never)
def _route_phase_topk[
    num_cores: Int, E: Int, TOP_K: Int
](
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    num_rows: Int,
):
    """Rows across cores and threads; each row's `E` scores through the
    softmax kernel's three passes, the top-k kernel's row scan, the
    reduce kernel's fp32 row sum, then the graph's fp16 divide and
    per-expert multiply. HVX threads only."""
    var core_id = Int(npu_core_idx())
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, num_cores
    )
    comptime width = simd_width_of[
        DType.float16, target=default_qaic_accelerator()
    ]()
    comptime row_bytes = align_up(E * 2, HVX_VECTOR_SIZE)

    var vtcm = VTCMAllocator()
    var pes_vtcm = vtcm.alloc(row_bytes).unsafe_bitcast[Float16]()
    var scratch = vtcm.alloc(NUM_COMPUTE_THREADS * 3 * row_bytes)
    var mine = scratch.unsafe_offset(thread_id * 3 * row_bytes)
    var row_vtcm = mine.unsafe_bitcast[Float16]()
    var probs = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float16]()
    var vals = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float16]()
    var idx = mine.unsafe_offset(2 * row_bytes + row_bytes // 2).unsafe_bitcast[
        Int32
    ]()
    if thread_id == 0:
        var hp = DMAOps.submit_linear(
            0,
            per_expert_scale.unsafe_bitcast[UInt8](),
            UInt32(E * 2),
            pes_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(hp)
    sync_hvx_threads(UInt32(thread_id))
    if rows_this_core <= 0:
        return

    for local_row in range(thread_id, rows_this_core, NUM_COMPUTE_THREADS):
        var row = start_row + local_row
        var h = DMAOps.submit_linear(
            UInt32(thread_id),
            scores.unsafe_offset(row * E).unsafe_bitcast[UInt8](),
            UInt32(E * 2),
            row_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h)
        _route_softmax_row[E](probs, row_vtcm, rows_this_core)
        _topk_row[DType.float16, width](probs, vals, idx, E, TOP_K)
        var total = _route_topk_sum[TOP_K](vals)
        var w_row = router_weight.unsafe_offset(row * TOP_K)
        var i_row = router_idx.unsafe_offset(row * TOP_K)
        for k in range(TOP_K):
            var e = Int(idx.unsafe_offset(k)[])
            w_row.unsafe_offset(k)[] = (
                vals.unsafe_offset(k)[] / total
            ) * pes_vtcm.unsafe_offset(e)[]
            i_row.unsafe_offset(k)[] = Int32(e)


# ===----------------------------------------------------------------------=== #
# Phase D: the counting sort, one thread.
# ===----------------------------------------------------------------------=== #


@always_inline
def _counting_sort(
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    cursor: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    n: Int,
    num_experts: Int,
):
    """`moe.create.indices`'s pass (`moe_create_indices.mojo`) for `n`
    routed slots, with `cursor` as `num_experts` words of scratch."""
    for e in range(num_experts):
        cursor.unsafe_store(e, UInt32(0))
    for i in range(n):
        var e = Int(router_idx.unsafe_load(i))
        cursor.unsafe_store(e, cursor.unsafe_load(e) + 1)
    var max_count: UInt32 = 0
    var num_active: UInt32 = 0
    for e in range(num_experts):
        var c = cursor.unsafe_load(e)
        if c > max_count:
            max_count = c
        if c > 0:
            num_active += 1
    expert_usage_stats.unsafe_store(0, max_count)
    expert_usage_stats.unsafe_store(1, num_active)
    var offset: UInt32 = 0
    for e in range(num_experts):
        expert_start_indices.unsafe_store(e, offset)
        var c = cursor.unsafe_load(e)
        cursor.unsafe_store(e, offset)
        offset += c
        expert_ids.unsafe_store(e, Int32(e))
    expert_start_indices.unsafe_store(num_experts, offset)
    for i in range(n):
        var e = Int(router_idx.unsafe_load(i))
        var pos = cursor.unsafe_load(e)
        cursor.unsafe_store(e, pos + 1)
        token_expert_order.unsafe_store(Int(pos), UInt32(i))
        restore_token_order.unsafe_store(i, pos)


@inline(.always)
def _counting_sort_distinct[
    TOP_K: Int
](
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    cursor: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    num_experts: Int,
):
    """`_counting_sort` of one row's `TOP_K` slots, with the same outputs.
    One row's top-k experts are distinct, so every selected expert holds one
    slot, a slot's position is its expert's rank among the selected, and
    `expert_start_indices[e]` counts the selected experts below `e`, a
    compare per selected expert over a vector of `e`. Repeated experts,
    which only a NaN row produces, take `_counting_sort`.
    `expert_start_indices` and `expert_ids` are written a whole vector at a
    time, so their buffers must hold `num_experts + 1` and `num_experts`
    entries rounded up to a vector."""
    var ranks = StaticTuple[UInt32, TOP_K]()
    var distinct = True
    comptime for i in range(TOP_K):
        var e_i = router_idx.unsafe_offset(i)[]
        var r: UInt32 = 0
        comptime for j in range(TOP_K):
            if router_idx.unsafe_offset(j)[] < e_i:
                r += 1
            comptime if j != i:
                if router_idx.unsafe_offset(j)[] == e_i:
                    distinct = False
        ranks[i] = r
    if not distinct:
        _counting_sort(
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            cursor,
            router_idx,
            TOP_K,
            num_experts,
        )
        return
    comptime for i in range(TOP_K):
        restore_token_order.unsafe_offset(i)[] = ranks[i]
        token_expert_order.unsafe_offset(Int(ranks[i]))[] = UInt32(i)
    expert_usage_stats[] = 1 if TOP_K > 0 else 0
    expert_usage_stats.unsafe_offset(1)[] = UInt32(TOP_K)
    comptime W = HVX_VECTOR_SIZE // size_of[Int32]()
    var lanes = iota[DType.int32, W]()
    for e0 in range(0, num_experts + 1, W):
        var e = lanes + Int32(e0)
        var below = SIMD[DType.int32, W](0)
        comptime for k in range(TOP_K):
            below += e.gt(
                SIMD[DType.int32, W](router_idx.unsafe_offset(k)[])
            ).select(SIMD[DType.int32, W](1), SIMD[DType.int32, W](0))
        expert_start_indices.unsafe_bitcast[Int32]().unsafe_store[width=W](
            e0, below
        )
        if e0 < num_experts:
            expert_ids.unsafe_store[width=W](e0, e)


def _route_sort_vtcm_bytes(n: Int, num_experts: Int) -> Int:
    """Returns a bound on the VTCM `_route_phase_indices` takes to sort `n`
    slots there."""
    return 3 * align_up(n * 4, HVX_VECTOR_SIZE) + 4 * align_up(
        (num_experts + 1) * 4, HVX_VECTOR_SIZE
    )


@inline(.never)
def _route_phase_indices(
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    n: Int,
    num_experts: Int,
):
    """`_counting_sort` on core 0, thread 0. When the slots and tables fit
    VTCM, it sorts VTCM copies, which DMA moves in and out, since its scalar
    loads and stores cost far more in DDR; otherwise it sorts in DDR."""
    if Int(npu_core_idx()) != 0 or Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var cursor = vtcm.alloc[UInt32](num_experts)
    var staged = _route_sort_vtcm_bytes(n, num_experts) <= DRAGONFLY_VTCM_BYTES
    var idx = router_idx
    var order = token_expert_order
    var restore = restore_token_order
    var starts = expert_start_indices
    var ids = expert_ids
    var usage = expert_usage_stats
    if staged:
        idx = vtcm.alloc[Int32](n)
        order = vtcm.alloc[UInt32](n)
        restore = vtcm.alloc[UInt32](n)
        starts = vtcm.alloc[UInt32](num_experts + 1)
        ids = vtcm.alloc[Int32](num_experts)
        usage = vtcm.alloc[UInt32](2)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                0,
                router_idx.unsafe_bitcast[UInt8](),
                n * 4,
                idx.unsafe_bitcast[UInt8](),
                0,
            )
        )
    _counting_sort(
        order, starts, restore, ids, usage, cursor, idx, n, num_experts
    )
    if not staged:
        return
    _ = DMAOps.submit_linear_burst(
        0,
        order.unsafe_bitcast[UInt8](),
        n * 4,
        token_expert_order.unsafe_bitcast[UInt8](),
        False,
    )
    _ = DMAOps.submit_linear_burst(
        0,
        restore.unsafe_bitcast[UInt8](),
        n * 4,
        restore_token_order.unsafe_bitcast[UInt8](),
        False,
    )
    _ = DMAOps.submit_linear_burst(
        0,
        starts.unsafe_bitcast[UInt8](),
        (num_experts + 1) * 4,
        expert_start_indices.unsafe_bitcast[UInt8](),
        False,
    )
    _ = DMAOps.submit_linear_burst(
        0,
        ids.unsafe_bitcast[UInt8](),
        num_experts * 4,
        expert_ids.unsafe_bitcast[UInt8](),
        False,
    )
    _ = DMAOps.wait(
        DMAOps.submit_linear_burst(
            0,
            usage.unsafe_bitcast[UInt8](),
            2 * 4,
            expert_usage_stats.unsafe_bitcast[UInt8](),
            True,
        )
    )


# ===----------------------------------------------------------------------=== #
# Phase E: the expert-order gather.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _burst_copy(
    thread_id: Int,
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    length: Int,
    last: Bool,
):
    """Copies `length` halves from `src` to `dst`, one copy of the calling
    HVX thread's burst; `last` marks its final copy. The qshim API does not
    guarantee that DMAs execute in order, and `qshimUDmaWait` blocks only on
    its own transfer, so the final copy takes the only handle and is an
    ordering point (`DMAOps.submit_linear_burst`): waiting on it covers the
    burst."""
    var h = DMAOps.submit_linear_burst(
        UInt32(thread_id),
        src.unsafe_bitcast[UInt8](),
        length * 2,
        dst.unsafe_bitcast[UInt8](),
        last,
    )
    if last:
        _ = DMAOps.wait(h)


@inline(.never)
def _route_phase_gather[
    num_cores: Int, TOP_K: Int
](
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_rows: Int,
    length: Int,
):
    """`expert_in[p] = expert_x[token_expert_order[p] // TOP_K]`, rows dealt
    across the HVX threads of every core, each copying its rows as one
    burst (`_burst_copy`)."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var lanes = min(num_cores, Int(npu_num_cores())) * NUM_COMPUTE_THREADS
    var lane = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + thread_id
    for p in range(lane, total_rows, lanes):
        var t = Int(token_expert_order.unsafe_load(p)) // TOP_K
        _burst_copy(
            thread_id,
            expert_in.unsafe_offset(p * length),
            expert_x.unsafe_offset(t * length),
            length,
            p + lanes >= total_rows,
        )


# ===----------------------------------------------------------------------=== #
# Kernels and dispatch.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def gemma4_moe_route_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    with_gemv: Bool,
    with_norms: Bool,
    with_routing: Bool,
](
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    length: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
):
    """Device entry point; the phases are selected at compile time so the
    prefill path can run the norms, the HMX matmul and the routing as three
    launches. `@inline(.never)` on each phase is load-bearing."""
    comptime if with_norms:
        _route_phase_norms[num_cores=num_cores, multiply_before_cast=True](
            residual_out,
            mlp_in,
            expert_x,
            router_in,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            root,
            num_rows,
            length,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )
    comptime if with_gemv:
        global_barrier[num_cores]()
        _route_phase_gemv[num_cores](
            scores, router_in, router_w, num_rows, length, E
        )
    comptime if with_routing:
        comptime if with_norms or with_gemv:
            global_barrier[num_cores]()
        _route_phase_topk[num_cores, E, TOP_K](
            router_idx, router_weight, scores, per_expert_scale, num_rows
        )
        global_barrier[num_cores]()
        _route_phase_indices(
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            router_idx,
            num_rows * TOP_K,
            E,
        )
        global_barrier[num_cores]()
        _route_phase_gather[num_cores, TOP_K](
            expert_in, expert_x, token_expert_order, num_rows * TOP_K, length
        )


def _route_launch[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    with_gemv: Bool,
    with_norms: Bool,
    with_routing: Bool,
](
    ctx: DeviceContext,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    length: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
) raises:
    comptime npu_fn = gemma4_moe_route_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        with_gemv=with_gemv,
        with_norms=with_norms,
        with_routing=with_routing,
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        attn,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        root,
        num_rows,
        length,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
    )


def gemma4_moe_route_dispatch[
    E: Int,
    TOP_K: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    ctx: DeviceContext,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    length: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
) raises:
    """Enqueues the route as one launch for up to `ROUTE_GEMV_MAX_ROWS` rows,
    else as the norms, the HMX router matmul and the routing. `expert_x`
    `[rows, length]`, `router_in` `[rows, length]` and `scores` `[rows, E]`
    are DDR scratch the calling op owns as outputs; `expert_in` is
    `[rows * TOP_K, length]`."""
    if num_rows < 1:
        raise Error("gemma4_moe_route_dispatch: num_rows must be positive")
    if length % _VEC_W != 0:
        raise Error(
            "gemma4_moe_route_dispatch: length must be a multiple of 64"
        )
    if num_rows <= ROUTE_GEMV_MAX_ROWS:
        _route_launch[num_cores, E, TOP_K, True, True, True](
            ctx,
            residual_out,
            mlp_in,
            expert_in,
            router_idx,
            router_weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            restore_token_order,
            token_expert_order,
            expert_x,
            router_in,
            scores,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            router_w,
            per_expert_scale,
            root,
            num_rows,
            length,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )
        return
    _route_launch[num_cores, E, TOP_K, False, True, False](
        ctx,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        attn,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        root,
        num_rows,
        length,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
    )
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True](
        scores,
        router_in,
        router_w,
        Int32(num_rows),
        Int32(length),
        Int32(E),
        ctx,
    )
    _route_launch[num_cores, E, TOP_K, False, False, True](
        ctx,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        attn,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        root,
        num_rows,
        length,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
    )
