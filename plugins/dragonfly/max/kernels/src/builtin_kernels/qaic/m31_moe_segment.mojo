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
"""MiniMax-M3.1's MoE segment megakernel.

The whole chain of kernels between two collectives as ONE launch, per MoE
layer over the router GEMV's decode band: the shared-expert projections
and SwiGLU-oai, the routing prefix (router GEMV -> barrier -> route row ->
barrier -> counting sort -> barrier -> activation permute), the routed
experts' grouped gate/up/down MXFP4 GEMVs with their SwiGLU-oai, the
restore gather, `mo.moe.combine`, and the `routed + shared` add.

Every phase is the production kernel's own body, called at the same shapes
the unfused graph launches it at, with the same core/thread mapping the
body's own `npu_core_idx`/`npu_thread_idx` gates derive; the phases meet
at `global_barrier` exactly where the unfused chain's dispatch boundaries
sit. The routing phases are `minimax_m3_router.mojo`'s own (the GEMV and
the route row), the sort is `_moe_create_indices_kernel`, the shared and
routed projections are `gemv_mxfp6_kernel` / `grouped_gemv_mxfp4_kernel`,
and the combine is `combine_impl`. The SwiGLU-oai leaf computes
`mo.sigmoid`'s registered body, the one the graph's generated elementwise
runs.

The phases run in the unfused chain's order, separated by barriers, with
no overlap. `m31_moe_segment_kernel_fits` bounds the rows the launch
serves; `moe.minimax_m3_moe_segment_fall` runs larger row counts as the
unfused chain.
"""

from std.math import exp, min
from std.sys import simd_width_of

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.sync import sync_hvx_threads
from qaic_std.target import npu_core_idx, npu_num_cores, npu_thread_idx

from .gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS, _NUM_COMPUTE_THREADS
from .gemv_mxfp6 import gemv_mxfp6_kernel
from .grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    GROUPED_GEMV_SMALL_ROWS_MAX,
)
from .grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    grouped_gemv_mxfp4_applies,
    grouped_gemv_mxfp4_kernel,
)
from .minimax_m3_router import _router_phase_gemv, _router_phase_route
from .moe_combine import combine_impl
from .moe_create_indices import _moe_create_indices_kernel
from .utils import DRAGONFLY_NUM_CORES, global_barrier

# The fp16 SwiGLU-oai constants (mlp.py's `swiglu_oai`).
comptime _ALPHA = 1.702
comptime _LIMIT = 7.0

# One HVX vector of fp16: the copy phases' width.
comptime _KV: Int = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()


# ===----------------------------------------------------------------------=== #
# Phase bodies. The unfused chain launches the same bodies on their own
# (the standalone kernels below), so both paths run the same code per
# phase.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _m31seg_sort_phase[
    E: Int
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
):
    """The counting sort on core 0: `minimax_m3_router_moe`'s `_moe_phase_sort`
    pattern (the production kernel's own body, deterministic, so the core-0
    gate changes no bit)."""
    if Int(npu_core_idx()) != 0:
        return
    _moe_create_indices_kernel(
        picks,
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
        E,
    )


@inline(.never)
def _m31seg_permute_phase[
    TOP_K: Int
](
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
    k_len: Int,
):
    """The activation permute gather: `permuted[pos] =
    router_in[token_expert_order[pos] // TOP_K]` verbatim, the slots dealt
    across the live cores' compute threads by contiguous ranges
    (`minimax_m3_router_moe`'s `_moe_phase_permute`, a pure row copy)."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(
        Int(DRAGONFLY_NUM_CORES), Int(npu_num_cores())
    )
    var total_threads = effective_num_cores * _NUM_COMPUTE_THREADS
    var t = core_id * _NUM_COMPUTE_THREADS + thread_id
    var per = n // total_threads
    var rem = n % total_threads
    var lo = t * per + min(t, rem)
    var cnt = per + Int(t < rem)
    for p in range(cnt):
        var pos = lo + p
        var slot = Int(token_expert_order.unsafe_load(pos))
        var src = router_in.unsafe_offset((slot // TOP_K) * k_len)
        var dst = permuted.unsafe_offset(pos * k_len)
        for c in range(k_len // _KV):
            dst.unsafe_store[width=_KV](
                c * _KV, src.unsafe_load[width=_KV](c * _KV)
            )


@inline(.never)
def _m31seg_restore_phase(
    restored: Pointer[Float16, MutUnsafeAnyOrigin],
    down: Pointer[Float16, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
    k_len: Int,
):
    """The restore gather: `restored[i] = down[restore_token_order[i]]`,
    the graph's `ops.gather(down, restore_token_order, axis=0)` (moe.py:276)
    as a pure row copy, slots dealt like the permute's."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(
        Int(DRAGONFLY_NUM_CORES), Int(npu_num_cores())
    )
    var total_threads = effective_num_cores * _NUM_COMPUTE_THREADS
    var t = core_id * _NUM_COMPUTE_THREADS + thread_id
    var per = n // total_threads
    var rem = n % total_threads
    var lo = t * per + min(t, rem)
    var cnt = per + Int(t < rem)
    for p in range(cnt):
        var pos = lo + p
        var slot = Int(restore_token_order.unsafe_load(pos))
        var src = down.unsafe_offset(slot * k_len)
        var dst = restored.unsafe_offset(pos * k_len)
        for c in range(k_len // _KV):
            dst.unsafe_store[width=_KV](
                c * _KV, src.unsafe_load[width=_KV](c * _KV)
            )


@inline(.never)
def _m31seg_swiglu_rows_phase(
    act_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_v: Pointer[Float16, MutUnsafeAnyOrigin],
    up_v: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    """SwiGLU-oai over `count` flat fp16 elements (fp32 intermediates,
    `mo.sigmoid`'s registered body, the fp16 cast at the end), the
    elements dealt across the compute threads by contiguous ranges."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(
        Int(DRAGONFLY_NUM_CORES), Int(npu_num_cores())
    )
    var total_threads = effective_num_cores * _NUM_COMPUTE_THREADS
    var t = core_id * _NUM_COMPUTE_THREADS + thread_id
    var per = count // total_threads
    var rem = count % total_threads
    var lo = t * per + min(t, rem)
    var cnt = per + Int(t < rem)
    for p in range(cnt):
        var i = lo + p
        var g = Float32(gate_v.unsafe_offset(i).unsafe_load())
        var u = Float32(up_v.unsafe_offset(i).unsafe_load())
        var gc = min(g, Float32(_LIMIT))
        var uc = max(min(u, Float32(_LIMIT)), Float32(-_LIMIT))
        # mo.sigmoid's registered elementwise body, verbatim: the f32
        # accum cast is the identity here, the divide is the scalar
        # libcall, and std.math.exp is the graph body's own exp.
        var x = gc * Float32(_ALPHA)
        var sig = Float32(1.0) / (Float32(1.0) + exp(-x))
        act_out.unsafe_offset(i).unsafe_store(
            Float16(gc * sig * (uc + Float32(1.0)))
        )


@inline(.never)
def _m31seg_add_phase(
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    lhs: Pointer[Float16, MutUnsafeAnyOrigin],
    rhs: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    """The `routed + shared` add (moe.py:283) as a vector fp16 add, the
    count dealt across the compute threads by contiguous ranges. fp16
    addition is exact per element, so the partition cannot change bits."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(
        Int(DRAGONFLY_NUM_CORES), Int(npu_num_cores())
    )
    var total_threads = effective_num_cores * _NUM_COMPUTE_THREADS
    var t = core_id * _NUM_COMPUTE_THREADS + thread_id
    var per = count // total_threads
    var rem = count % total_threads
    var lo = t * per + min(t, rem)
    var cnt = per + Int(t < rem)
    var o = seg_out.unsafe_offset(lo)
    var l = lhs.unsafe_offset(lo)
    var r = rhs.unsafe_offset(lo)
    for i in range(cnt):
        o.unsafe_store(i, l.unsafe_load(i) + r.unsafe_load(i))


@always_inline
def _m31seg_vec_range(vecs: Int) -> Tuple[Int, Int]:
    """This compute thread's contiguous `[lo, lo + cnt)` share of `vecs`
    whole vectors, the elements' contiguous-range split at vector grain so
    every vector access stays vector aligned."""
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(
        Int(DRAGONFLY_NUM_CORES), Int(npu_num_cores())
    )
    var total_threads = effective_num_cores * _NUM_COMPUTE_THREADS
    var t = core_id * _NUM_COMPUTE_THREADS + Int(npu_thread_idx())
    var per = vecs // total_threads
    var rem = vecs % total_threads
    return (t * per + min(t, rem), per + Int(t < rem))


@inline(.never)
def _m31seg_add_vec_phase(
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    lhs: Pointer[Float16, MutUnsafeAnyOrigin],
    rhs: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    """`_m31seg_add_phase` over HVX vectors: the scalar form's per-element
    DDR round trips are slow at large row counts. An fp16 add rounds the same
    in a vector lane as in a scalar, so the bits match."""
    if Int(npu_thread_idx()) >= _NUM_COMPUTE_THREADS:
        return
    var vecs = count // _KV
    var (lo, cnt) = _m31seg_vec_range(vecs)
    for p in range(lo, lo + cnt):
        var v = p * _KV
        seg_out.unsafe_store[width=_KV](
            v, lhs.unsafe_load[width=_KV](v) + rhs.unsafe_load[width=_KV](v)
        )
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        for i in range(vecs * _KV, count):
            seg_out.unsafe_store(i, lhs.unsafe_load(i) + rhs.unsafe_load(i))


@always_inline
def _m31seg_swiglu_scalar(g: Float32, u: Float32) -> Float16:
    """`_m31seg_swiglu_rows_phase`'s element math, verbatim."""
    var gc = min(g, Float32(_LIMIT))
    var uc = max(min(u, Float32(_LIMIT)), Float32(-_LIMIT))
    var x = gc * Float32(_ALPHA)
    var sig = Float32(1.0) / (Float32(1.0) + exp(-x))
    return Float16(gc * sig * (uc + Float32(1.0)))


@inline(.never)
def _m31seg_swiglu_vec_phase(
    act_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_v: Pointer[Float16, MutUnsafeAnyOrigin],
    up_v: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    """`_m31seg_swiglu_rows_phase` with vector loads and stores: the
    scalar form's per-element DDR round trips are slow at large row counts.
    The clamps and multiplies are lane-wise f32, the same IEEE operations
    as the scalar form's; the exp, the divide and the fp16 conversions
    stay per-lane scalar, so the bits match the scalar body."""
    comptime VF = simd_width_of[
        DType.float32, target=default_qaic_accelerator()
    ]()
    if Int(npu_thread_idx()) >= _NUM_COMPUTE_THREADS:
        return
    var vecs = count // VF
    var (lo, cnt) = _m31seg_vec_range(vecs)
    comptime one = SIMD[.float32, VF](1.0)
    comptime lim = SIMD[.float32, VF](_LIMIT)
    comptime nlim = SIMD[.float32, VF](-_LIMIT)
    comptime alpha = SIMD[.float32, VF](_ALPHA)
    for p in range(lo, lo + cnt):
        var v = p * VF
        var gh = gate_v.unsafe_load[width=VF](v)
        var uh = up_v.unsafe_load[width=VF](v)
        # The fp16<->f32 conversions stay per-lane scalar: the vector
        # conversion flushes fp16 subnormals (the tiny outputs of the
        # sigmoid's far negative tail) where the scalar one keeps them.
        var g = SIMD[.float32, VF]()
        var u = SIMD[.float32, VF]()
        comptime for j in range(VF):
            g[j] = Float32(gh[j])
            u[j] = Float32(uh[j])
        var gc = min(g, lim)
        var uc = max(min(u, lim), nlim)
        var x = gc * alpha
        var sig = SIMD[.float32, VF]()
        comptime for j in range(VF):
            sig[j] = Float32(1.0) / (Float32(1.0) + exp(-x[j]))
        var act = gc * sig * (uc + one)
        var res = SIMD[.float16, VF]()
        comptime for j in range(VF):
            res[j] = Float16(act[j])
        act_out.unsafe_store[width=VF](v, res)
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        for i in range(vecs * VF, count):
            act_out.unsafe_store(
                i,
                _m31seg_swiglu_scalar(
                    Float32(gate_v.unsafe_load(i)), Float32(up_v.unsafe_load(i))
                ),
            )


@inline(.never)
def _m31seg_sync_hvx():
    """The per-NSP HVX barrier, gated to the compute threads. Back-to-back
    kernel frames that re-stage VTCM need it between them: each frame's
    bump allocator restarts at offset 0, so a thread that finishes early
    could overwrite a window a slower same-NSP thread is still reading."""
    var tid = Int(npu_thread_idx())
    if tid < _NUM_COMPUTE_THREADS:
        sync_hvx_threads(UInt32(tid))


# ===----------------------------------------------------------------------=== #
# The megakernel.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def m31_moe_segment_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    scaling: Float32,
](
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    s_gate_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    s_up_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    s_down_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_gate_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_up_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_down_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    s_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    s_up: Pointer[Float16, MutUnsafeAnyOrigin],
    s_act: Pointer[Float16, MutUnsafeAnyOrigin],
    s_out: Pointer[Float16, MutUnsafeAnyOrigin],
    r_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    r_up: Pointer[Float16, MutUnsafeAnyOrigin],
    r_act: Pointer[Float16, MutUnsafeAnyOrigin],
    r_down: Pointer[Float16, MutUnsafeAnyOrigin],
    restored: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    inter: Int,
    rows: Int,
):
    """The MoE segment as one launch; see the module docstring. `@inline(.never)`
    on each phase is load-bearing: a phase returns out of its own frame
    rather than past the barrier that follows it (the merged router kernel's
    own rule).

    Args:
        seg_out: `[rows, hidden]` fp16, the segment's result (the FFN partial
            the next allreduce consumes).
        A: `[rows, hidden]` fp16, the post-attention-norm hidden state.
        gate_w: `[E, hidden]` fp16 router gate.
        bias: `[E]` f32 score correction bias.
        s_gate_w: The shared expert's gate packed MXFP6 grid (`ceildiv(N, 32)`
            tiles x `ceildiv(K, 128)` chunks x 3200 B).
        s_up_w: The shared expert's up packed MXFP6 grid, laid out as
            `s_gate_w`.
        s_down_w: The shared expert's down packed MXFP6 grid, laid out as
            `s_gate_w`.
        e_gate_w: The routed experts' gate packed MXFP4 grids
            `[E, tiles, chunks * 2176]`, every expert stacked.
        e_up_w: The routed experts' up packed MXFP4 grids, laid out as
            `e_gate_w`.
        e_down_w: The routed experts' down packed MXFP4 grids, laid out as
            `e_gate_w`.
        picks: The routing prefix's selected experts.
        groups: The routing prefix's selected expert groups.
        weights: The routing prefix's expert weights.
        logits: `[rows, E]` f32 router scratch.
        token_expert_order: The counting sort's token order grouped by expert.
        restore_token_order: The counting sort's inverse order, back to tokens.
        expert_start_indices: The counting sort's first row of each expert.
        expert_ids: The counting sort's active expert ids.
        expert_usage_stats: The counting sort's expert usage counts.
        permuted: `[rows * TOP_K, hidden]` fp16, the hidden rows in expert
            order.
        s_gate: The shared expert's `[rows, inter]` gate intermediate.
        s_up: The shared expert's `[rows, inter]` up intermediate.
        s_act: The shared expert's `[rows, inter]` activation.
        s_out: The shared expert's `[rows, hidden]` down output.
        r_gate: The routed experts' `[rows * TOP_K, inter]` gate intermediate.
        r_up: The routed experts' `[rows * TOP_K, inter]` up intermediate.
        r_act: The routed experts' `[rows * TOP_K, inter]` activation.
        r_down: The routed experts' `[rows * TOP_K, hidden]` down output.
        restored: `[rows * TOP_K, hidden]`, the routed outputs back in token
            order.
        hidden: The hidden width.
        inter: The intermediate width of the routed experts and of the
            shared expert; callers launch this only when the two agree.
        rows: Decode rows (1 at the serving shape).

    `_m31seg_sync_hvx` follows every per-row `gemv_mxfp6` frame: without
    it rows >= 2 race on the VTCM restage, and the s_down loop's trailing
    one also separates s_down from the router GEMV.
    """
    var n = rows * TOP_K

    # ===== shared expert first: it does not depend on the router (both
    # read A, write disjoint buffers, phase-local VTCM), so it does not
    # wait behind the routing barriers =====
    for r in range(rows):
        gemv_mxfp6_kernel[
            num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS
        ](
            s_gate.unsafe_offset(r * inter),
            A.unsafe_offset(r * hidden),
            s_gate_w,
            hidden,
            inter,
        )
        _m31seg_sync_hvx()
    for r in range(rows):
        gemv_mxfp6_kernel[
            num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS
        ](
            s_up.unsafe_offset(r * inter),
            A.unsafe_offset(r * hidden),
            s_up_w,
            hidden,
            inter,
        )
        _m31seg_sync_hvx()
    global_barrier[num_cores]()
    _m31seg_swiglu_rows_phase(s_act, s_gate, s_up, rows * inter)
    global_barrier[num_cores]()
    for r in range(rows):
        gemv_mxfp6_kernel[
            num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS
        ](
            s_out.unsafe_offset(r * hidden),
            s_act.unsafe_offset(r * inter),
            s_down_w,
            inter,
            hidden,
        )
        _m31seg_sync_hvx()

    # ===== routing prefix: the router's own phases =====
    _router_phase_gemv[num_cores, E](logits, A, gate_w, rows, hidden)
    global_barrier[num_cores]()
    _router_phase_route[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
    ](picks, groups, weights, logits, bias, rows)
    global_barrier[num_cores]()
    _m31seg_sort_phase[E](
        picks,
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
    )
    global_barrier[num_cores]()
    _m31seg_permute_phase[TOP_K](permuted, token_expert_order, A, n, hidden)
    global_barrier[num_cores]()

    # ===== routed experts: grouped gate | up GEMVs, SwiGLU, grouped down =====
    grouped_gemv_mxfp4_kernel[
        num_cores=num_cores, rows_max=GROUPED_GEMV_SMALL_ROWS_MAX
    ](
        r_gate,
        permuted,
        e_gate_w,
        expert_start_indices,
        expert_ids,
        E,
        n,
        hidden,
        inter,
        # Unread: these calls never gather.
        expert_start_indices,
    )
    grouped_gemv_mxfp4_kernel[
        num_cores=num_cores, rows_max=GROUPED_GEMV_SMALL_ROWS_MAX
    ](
        r_up,
        permuted,
        e_up_w,
        expert_start_indices,
        expert_ids,
        E,
        n,
        hidden,
        inter,
        # Unread: these calls never gather.
        expert_start_indices,
    )
    global_barrier[num_cores]()
    _m31seg_swiglu_rows_phase(r_act, r_gate, r_up, n * inter)
    global_barrier[num_cores]()
    grouped_gemv_mxfp4_kernel[
        num_cores=num_cores, rows_max=GROUPED_GEMV_SMALL_ROWS_MAX
    ](
        r_down,
        r_act,
        e_down_w,
        expert_start_indices,
        expert_ids,
        E,
        n,
        inter,
        hidden,
        # Unread: these calls never gather.
        expert_start_indices,
    )
    global_barrier[num_cores]()

    # ===== restore, combine, add =====
    _m31seg_restore_phase(restored, r_down, restore_token_order, n, hidden)
    global_barrier[num_cores]()
    combine_impl[acc_dtype=DType.float32, num_cores=num_cores](
        restored, weights, seg_out, rows, TOP_K, hidden
    )
    global_barrier[num_cores]()
    _m31seg_add_phase(seg_out, seg_out, s_out, rows * hidden)


# ===----------------------------------------------------------------------=== #
# Standalone phase launches (the unfused chain's).
# ===----------------------------------------------------------------------=== #


@inline(.never)
def m31seg_restore_kernel(
    restored: Pointer[Float16, MutUnsafeAnyOrigin],
    down: Pointer[Float16, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
    k_len: Int,
):
    _m31seg_restore_phase(restored, down, restore_token_order, n, k_len)


@inline(.never)
def m31seg_swiglu_kernel(
    act_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_v: Pointer[Float16, MutUnsafeAnyOrigin],
    up_v: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    _m31seg_swiglu_vec_phase(act_out, gate_v, up_v, count)


@inline(.never)
def m31seg_add_kernel(
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    lhs: Pointer[Float16, MutUnsafeAnyOrigin],
    rhs: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    _m31seg_add_vec_phase(seg_out, lhs, rhs, count)


def m31_moe_segment_kernel_fits(
    num_cores: Int,
    num_experts: Int,
    top_k: Int,
    rows: Int,
    hidden: Int,
    inter: Int,
) -> Bool:
    """Whether `m31_moe_segment_kernel` can run `rows` rows on `num_cores`.

    The kernel calls `grouped_gemv_mxfp4_kernel` for the routed gate/up and
    down projections directly, so it must pass the check the GEMV's own
    dispatcher makes: the routed rows against the staging slots, each
    worker's tiles against its fixed tile list, and VTCM. The tile check is
    what bounds the row count on ai200: its 32 workers take 6 down-projection
    tiles per active expert at hidden 6144, which passes the 64-entry list at
    11 experts, so 3 rows can already overrun it.
    """
    var n = rows * top_k
    return grouped_gemv_mxfp4_applies(
        num_cores, num_experts, n, hidden, inter
    ) and grouped_gemv_mxfp4_applies(num_cores, num_experts, n, inter, hidden)
