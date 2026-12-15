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
"""MiniMax-M3.1's MoE routing prefix as launches: the router, the counting
sort and the activation permute.

The prefix of the MoE layer -- the router gate GEMV, the sigmoid, the
correction bias, the top-4, the renormalized fp16 weights,
`moe_create_indices`'s counting sort, and the activation permute gather --
replacing the graph's seven dispatches per MoE layer (Matmul, __cast, __add,
topk_kernel, reduce_kernel, gather_nd, moe_create_indices) plus the permute
gather. `m31_moe_segment_fall.mojo`'s
unfused path calls `_router_moe_launch`.

The router phases are `minimax_m3_router.mojo`'s. The sort is the
production kernel's own body (`_moe_create_indices_kernel` from
`qaic.moe_create_indices`, called verbatim on core 0), so its five outputs
are bit-identical to `mo.moe.create.indices` by construction, and the
permute is a pure row copy.

The served graph is ragged -- one call site sees the decode rows and the
prefill chunks -- so the launch follows `gemma4_moe_route_dispatch`: a
single row runs as one launch (GEMV, route, sort, permute, separated by
`global_barrier`); more rows run the HMX matmul the unfused graph's own
gate projection runs at prefill, then the route phase over the matmul's
fp16 logits, then one sort-and-permute launch. `logits` and `logits_h` are
the scratch the two arms meet their phases in, each left untouched by the
other arm.
"""


from std.math import min
from std.sys import simd_width_of

from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_std.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from .matmul import matmul
from .minimax_m3_router import (
    _NUM_COMPUTE_THREADS,
    _router_phase_gemv,
    _router_phase_route,
    minimax_m3_router_prefill_kernel,
)
from .moe_create_indices import _moe_create_indices_kernel
from .utils import global_barrier

# The fp16 lanes one HVX vector wide: the permute's copy step.
comptime _KV: Int = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()


# ===----------------------------------------------------------------------=== #
# The sort and permute phases.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _moe_phase_sort[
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
    """The counting sort, on core 0 only: the production kernel's own body
    (its thread gate picks thread 0), so the five outputs are bit-identical
    to `mo.moe.create.indices` on the same picks."""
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
def _moe_phase_permute[
    num_cores: Int, TOP_K: Int
](
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
    k_len: Int,
):
    """The activation permute gather as one phase: each grouped slot `pos`
    holds `router_in[token_expert_order[pos] // TOP_K]` verbatim, the slots
    dealt across the live cores' compute threads by contiguous ranges. A
    pure row copy, bit-identical by construction."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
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


# ===----------------------------------------------------------------------=== #
# Kernels and dispatch.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def minimax_m3_router_moe_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    scaling: Float32,
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
):
    """The decode arm as one launch: the router GEMV, the barrier, the
    route phase, the barrier, the sort on core 0, the barrier, the permute.
    The MoE segment megakernel runs the same phases in the same order.
    `@inline(.never)` on each phase is load-bearing, since a phase returns
    out of its own frame rather than past the barrier behind it."""
    _router_phase_gemv[num_cores, E](
        logits, router_in, gate_w, num_rows, length
    )
    global_barrier[num_cores]()
    _router_phase_route[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
    ](picks, groups, weights, logits, bias, num_rows)
    global_barrier[num_cores]()
    var n = num_rows * TOP_K
    _moe_phase_sort[E](
        picks,
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
    )
    global_barrier[num_cores]()
    _moe_phase_permute[num_cores, TOP_K](
        permuted, token_expert_order, router_in, n, length
    )


@inline(.never)
def minimax_m3_router_moe_sortpermute_kernel[
    num_cores: Int, E: Int, TOP_K: Int
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
):
    """The prefill arm's third launch: the sort on core 0, the barrier, the
    permute. Second after the route launch, which is second after the HMX
    matmul; consecutive enqueues on one context run in order."""
    var n = num_rows * TOP_K
    _moe_phase_sort[E](
        picks,
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
    )
    global_barrier[num_cores]()
    _moe_phase_permute[num_cores, TOP_K](
        permuted, token_expert_order, router_in, n, length
    )


def _router_moe_launch[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    scaling: Float32,
](
    ctx: DeviceContext,
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    logits_h: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
) raises:
    """Compiles and enqueues the router, sort and permute: one launch for a
    single row, else the HMX matmul, the route phase and the sort-and-permute
    launch.

    Only one row takes the one-launch kernel: at 2-8 rows, composed with the
    qshmem allreduce, it served incoherent output, while the three launches
    are coherent at every row count. The cause is not known. The MoE segment
    megakernel runs the same router phases at 2-4 rows where
    `m31_moe_segment_kernel_fits` admits them (2 rows on ai200, whose
    tile list overflows at 3), so it may share the fault there; no device
    test covers those row counts yet."""
    if num_rows < 1:
        raise Error("minimax_m3_router_moe: rows must be positive")
    if num_rows == 1:
        comptime func = minimax_m3_router_moe_kernel[
            num_cores=num_cores,
            E=E,
            TOP_K=TOP_K,
            scaling=scaling,
        ]
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            picks,
            groups,
            weights,
            logits,
            router_in,
            gate_w,
            bias,
            permuted,
            token_expert_order,
            restore_token_order,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            num_rows,
            length,
        )
        return
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True](
        logits_h,
        router_in,
        gate_w,
        Int32(num_rows),
        Int32(length),
        Int32(E),
        ctx,
    )
    comptime rfunc = minimax_m3_router_prefill_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
    ]
    var rcompiled = ctx.compile_function[rfunc]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        rcompiled,
        picks,
        groups,
        weights,
        logits_h,
        bias,
        num_rows,
    )
    comptime sfunc = minimax_m3_router_moe_sortpermute_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
    ]
    var scompiled = ctx.compile_function[sfunc]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        scompiled,
        picks,
        router_in,
        permuted,
        token_expert_order,
        restore_token_order,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        num_rows,
        length,
    )
