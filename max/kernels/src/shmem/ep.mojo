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


"""
Helper functions for Expert Parallelism (EP) Communication Kernels.
"""

from max.gpu.primitives.grid_controls import (
    PDLLevel,
    pdl_launch_attributes,
    pdl_launch_config,
)
from max.gpu.host import (
    DeviceContext,
    FuncAttribute,
    GPUExecutionConfiguration,
    GridBlockLaunchConfig,
    default_accelerator,
)
from max.gpu.host.info import is_gpu
from std.math import ceildiv
from layout import DefaultEngine, TensorEngine, TensorLayout, TileTensor
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id
from std.sys.info import simd_width_of, size_of
from std.ffi import external_call, _get_global_or_null
from std.memory import OpaquePointer

from shmem import shmem_module_init, shmem_my_pe
from shmem.ep_comm import (
    EP_P2P_SMALL_COMBINE_BYTES,
    EP_P2P_SMALL_HIDDEN_MULTIPLE,
    EP_P2P_SMALL_MAX_TOKENS,
    EP_P2P_SMALL_NV_MAX_TOKENS,
    get_device_alignment,
    MAX_GPUS_PER_NODE,
    EP_PDL_MAX_RANKS,
    ep_mx_msg_bytes,
    EPLocalSyncCounters,
    ExpertLoadSink,
    NullExpertLoad,
    TokenFormat,
    dispatch_async_kernel,
    dispatch_wait_kernel,
    dispatch_kernel,
    combine_async_kernel,
    combine_wait_kernel,
    combine_kernel,
    p2p_small_combine_kernel,
    p2p_small_dispatch_kernel,
    p2p_small_nv_dispatch_kernel,
    p2p_prefill_combine_kernel,
    p2p_prefill_combine_prep_kernel,
    p2p_prefill_dispatch_count_kernel,
    p2p_prefill_dispatch_place_kernel,
    p2p_prefill_dispatch_send_kernel,
    EP_P2P_PREFILL_PLACE_THREADS,
    ep_p2p_prefill_on,
    EPCombineStoreFn,
    RouterWeightsFn,
    InputScalesFn,
)
from shmem.ep_local import ep_local_combine, ep_local_dispatch
from structured_kernels.trace_buf import NullTrace, TraceBuf


@inline(.always)
def global_cache_insert(key: String, value: OpaquePointer[mut=True, _]):
    """Inserts a pointer into the process-wide compiler runtime global cache.

    Stores `value` under `key` in the KGEN compiler runtime's global
    dictionary. Subsequent calls with the same `key` can retrieve the pointer
    via `_get_global_or_null`. Used to cache lazily-initialized resources
    (such as EP communicator handles) across kernel invocations without
    re-initialization overhead.

    Args:
        key: The string key to store `value` under.
        value: An opaque pointer to the resource to cache.
    """
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(key),
        value,
    )


@inline(.always)
def _ep_dispatch_wait_grid_dim(
    num_tokens: Int,
    n_local_experts: Int,
    sm_count: Int,
) -> Int:
    """Decode-fast-path grid sizing for dispatch_wait.

    `copy_received_tokens_to_output` assigns one local expert per SM via
    `local_expert_id = umod(sm_id, n_local_experts)`, so the active comm-SM
    count must be at least `n_local_experts` for correctness. We scale beyond
    that floor with `num_tokens` so prefill batches still get full parallelism.
    """
    # comm SMs >= n_local_experts (correctness); plus 1 aux SM.
    return min(n_local_experts + max(num_tokens, 0) + 1, sm_count)


@inline(.always)
def _ep_combine_wait_grid_dim(
    num_tokens: Int,
    n_chunks_per_tok: Int,
    n_warps_per_block: Int,
    sm_count: Int,
) -> Int:
    """Decode-fast-path grid sizing for combine_wait.

    `reduce_and_copy_to_output` distributes `num_tokens * n_chunks_per_tok`
    chunks across `n_warps_per_block * (grid_dim.x - 1)` warps. Size the grid
    so each warp handles ~1 chunk in the small-batch case and we cap at the
    hardware SM count for large batches. The `+1` accounts for the aux SM.
    """
    var work_units = max(num_tokens * n_chunks_per_tok, 1)
    var reduce_sms = ceildiv(work_units, max(n_warps_per_block, 1))
    return min(reduce_sms + 1, sm_count)


@inline(.always)
def pack_ptrs_array[
    ptrs_layout: TensorLayout,
    //,
    ptr_type: DType,
    local_rank_only: Bool = False,
    n_gpus_per_node: Int = 1 if local_rank_only else ptrs_layout.static_shape[
        0
    ],
](
    _ptrs: TileTensor[.uint64, ptrs_layout, ...],
    my_rank: Int32,
    out result: Array[
        MutPointer[Scalar[ptr_type], MutUnsafeUntrackedOrigin], n_gpus_per_node
    ],
):
    """Pack the pointers into an inline array.

    Reads device addresses from `_ptrs` and produces an `Array` of
    `Pointer[Scalar[ptr_type]]` entries to pass to an EP kernel. When
    `local_rank_only` is set, every entry is filled with the address at
    `my_rank` instead of one address per rank.

    Parameters:
        ptrs_layout: Layout of the `_ptrs` input tensor (inferred).
        ptr_type: Element `DType` the packed pointers point to.
        local_rank_only: Whether to replicate only the local rank's pointer
            across all entries (defaults to `False`).
        n_gpus_per_node: Number of entries in the output array, one per local
            GPU (defaults to `1` when `local_rank_only` is set, otherwise
            `ptrs_layout.static_shape[0]`).

    Args:
        _ptrs: 1D `uint64` tensor of device addresses, one per rank.
        my_rank: Rank index of the calling device within the communicator.
    """
    comptime assert _ptrs.flat_rank == 1, "Pointers must be a 1D tensor."

    @inline(.always)
    def ptr_arr_init(
        i: Int,
    ) {imm} -> MutPointer[Scalar[ptr_type], MutUnsafeUntrackedOrigin]:
        comptime if local_rank_only:
            return MutPointer[Scalar[ptr_type], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(_ptrs[my_rank])
            )
        else:
            return MutPointer[Scalar[ptr_type], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(_ptrs[i])
            )

    var ptr_arr = Array[_, n_gpus_per_node](fill_with=ptr_arr_init)

    return ptr_arr^


@inline(.always)
def ep_token_recv[n_nodes: Int]() -> Bool:
    """Returns whether the dispatch receives each token once per rank.

    Within one node every rank stores straight into its peers' receive
    buffers, so a token is copied to a rank once and listed under each of its
    experts there. Across nodes SHMEM puts publish each expert through its own
    channel, so each routed pair keeps its own message slot.

    Parameters:
        n_nodes: Number of physical nodes.

    Returns:
        The `token_recv` parameter of the dispatch kernels.
    """
    return n_nodes == 1


def ep_p2p_small_on[
    n_experts: Int,
    top_k: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool,
    is_amd: Bool,
    p2p_small_max_tokens: Int,
    hidden_size: Int,
    counter_words: Int,
]() -> Bool:
    """Returns whether the fused dispatch and combine take the P2P small path.

    Both read this one gate, so they always pair. The graph opts in by giving
    the counter buffer the small path's words, and does so only when every
    device holds within one token of every other (see
    `ep_fused_dispatch_kernel_api`).

    Parameters:
        n_experts: Total number of experts.
        top_k: Experts each token is routed to.
        max_token_per_rank: Maximum tokens a device dispatches.
        n_gpus_per_node: Number of GPUs per node.
        n_nodes: Number of physical nodes.
        fused_shared_expert: Whether the shared expert rides the dispatch.
        skip_a2a: Whether each device routes within itself.
        is_amd: Whether the target is an AMD GPU.
        p2p_small_max_tokens: The small path's bound; 0 turns it off.
        hidden_size: Model hidden size, which the dispatch and the combine
            both know.
        counter_words: Elements of the counter buffer (-1 when dynamic).

    Returns:
        Whether the small path's kernels run.
    """
    return (
        fused_shared_expert
        and not skip_a2a
        and n_nodes == 1
        and is_amd
        and p2p_small_max_tokens > 0
        and max_token_per_rank >= p2p_small_max_tokens
        and n_gpus_per_node <= MAX_GPUS_PER_NODE
        and n_gpus_per_node * p2p_small_max_tokens <= 256
        # One small-kernel thread per local expert group and the shared one.
        and n_experts // n_gpus_per_node + 1 < 256
        and top_k * p2p_small_max_tokens * 4 <= EP_P2P_SMALL_COMBINE_BYTES
        # `_p2p_copy_from_peer` moves whole 16-byte vectors; a message is a
        # sum of terms aligned to the device alignment.
        and get_device_alignment() % 16 == 0
        # `p2p_small_combine_kernel` moves one wavefront of vectors per chunk.
        # The gate cannot see the combine dtype, so it takes the narrowest
        # one (16 elements per vector), which divides every other width.
        and hidden_size % EP_P2P_SMALL_HIDDEN_MULTIPLE == 0
        and EPLocalSyncCounters[n_experts].has_p2p_small_words(counter_words)
    )


def ep_p2p_small_nv_on[
    n_experts: Int,
    top_k: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool,
    is_nvidia: Bool,
    hidden_size: Int,
    counter_words: Int,
]() -> Bool:
    """Returns whether the single-launch NVIDIA P2P small path is eligible."""
    comptime S = EP_P2P_SMALL_NV_MAX_TOKENS
    comptime max_row_list_bytes = 28672
    return (
        not fused_shared_expert
        and not skip_a2a
        and n_nodes == 1
        and is_nvidia
        and max_token_per_rank >= 2 * S
        and n_gpus_per_node <= MAX_GPUS_PER_NODE
        and n_experts // n_gpus_per_node <= 256
        and top_k <= 12
        and n_gpus_per_node * S * top_k * 4 <= max_row_list_bytes
        and hidden_size % 512 == 0
        and EPLocalSyncCounters[n_experts].has_p2p_small_words(counter_words)
    )


@always_inline
def ep_local_on[
    skip_a2a: Bool,
    *,
    local_rows: Bool = True,
    has_router_weights: Bool = True,
]() -> Bool:
    """Returns whether a fused dispatch or combine runs within one device.

    In the all-reduce mode every device holds every row, so
    `ep_local_dispatch` and `ep_local_combine` replace the protocol kernels
    and their cross-CTA handoffs, with the same results bit for bit. Either
    one pairs with the other's protocol kernels, so the dispatch and the
    combine decide on their own.

    Parameters:
        skip_a2a: Whether each device routes within itself.
        local_rows: Whether the dispatch's token format writes local rows
            (`TokenFormat.local_rows`). Defaults to True, for the combine,
            which reads the rows of any format.
        has_router_weights: Whether the combine sums the routed rows by
            weight, which the local combine always does. Defaults to True,
            for the dispatch.

    Returns:
        Whether `ep_local_dispatch` or `ep_local_combine` runs.
    """
    return skip_a2a and local_rows and has_router_weights


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Async Dispatch
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_dispatch_async_kernel_api[
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    TopkIdsEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    //,
    token_fmt_type: TokenFormat,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    use_shmem: Bool = (n_nodes > 1),
](
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[mut=False, Engine=InputTokensEngine, ...],
    topk_ids: TileTensor[mut=False, .int32, Engine=TopkIdsEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
) raises:
    """Execute the Expert Parallelism async dispatch kernel at unit input scale.

    See the overload taking `input_scales_fn`.

    Parameters:
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        TopkIdsEngine: Storage engine backing the `topk_ids` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        token_fmt_type: Token format type.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        use_shmem: Whether to enable SHMEM communication.

    Arguments:
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Tokens to dispatch to experts.
        topk_ids: Expert assignments from router.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer
    """

    # Stands in for the input scales `has_input_scales=False` never reads.
    @inline(.always)
    def no_input_scales[dtype: DType](expert_id: Int) -> Scalar[dtype]:
        return Scalar[dtype](1)

    ep_dispatch_async_kernel_api[
        token_fmt_type,
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        use_shmem,
        has_input_scales=False,
    ](
        atomic_counters,
        input_tokens,
        topk_ids,
        send_ptrs,
        recv_ptrs,
        recv_count_ptrs,
        context,
        no_input_scales,
    )


@inline(.always)
def ep_dispatch_async_kernel_api[
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    TopkIdsEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    InputScalesFnType: InputScalesFn,
    //,
    token_fmt_type: TokenFormat,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    use_shmem: Bool = (n_nodes > 1),
    has_input_scales: Bool = True,
](
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[mut=False, Engine=InputTokensEngine, ...],
    topk_ids: TileTensor[mut=False, .int32, Engine=TopkIdsEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    input_scales_fn: InputScalesFnType,
) raises:
    """Execute the Expert Parallelism async dispatch kernel.

    This function launches the dispatch_async_kernel from ep_comm.mojo to
    initiate token distribution across expert devices. In multi-node
    scenarios, all the communication buffers need to be allocated using
    `shmem_malloc`.

    Parameters:
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        TopkIdsEngine: Storage engine backing the `topk_ids` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        InputScalesFnType: The type of `input_scales_fn` (inferred).
        token_fmt_type: Token format type.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        use_shmem: Whether to enable SHMEM communication.
        has_input_scales: Whether `input_scales_fn` supplies the input scale.
            The overload without `input_scales_fn` passes `False`.

    Arguments:
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Tokens to dispatch to experts.
        topk_ids: Expert assignments from router.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer
        input_scales_fn: The input scales. It runs on the device, so it must
            copy what it captures.
    """

    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    comptime assert (
        input_tokens.static_shape[1] == token_fmt_type.hid_dim
    ), "EP dispatch: input tokens shape doesn't match hidden size."
    comptime assert (
        topk_ids.static_shape[1] == token_fmt_type.top_k
    ), "EP dispatch: topk ids shape doesn't match top k."
    comptime assert (
        send_ptrs.flat_rank == 1
    ), "Send pointers must be a 1D tensor."

    debug_assert[assert_mode="safe"](
        Int(input_tokens.dim(0)) <= max_token_per_rank,
        "Cannot dispatch EP kernel with ",
        input_tokens.dim(0),
        " input tokens when the maximum tokens per rank is ",
        max_token_per_rank,
    )

    var gpu_ctx = context

    comptime n_ranks = n_gpus_per_node * n_nodes
    comptime hw_info = gpu_ctx.default_device_info

    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    comptime dispatch_async = dispatch_async_kernel[
        input_tokens.dtype,
        hw_info.max_thread_block_size,
        input_tokens.LayoutType,
        topk_ids.LayoutType,
        hw_info.sm_count,
        n_experts,
        n_ranks,
        max_token_per_rank,
        n_gpus_per_node,
        token_fmt_type,
        InputScalesFnType=InputScalesFnType,
        has_input_scales=has_input_scales,
        use_shmem=use_shmem,
        token_recv=ep_token_recv[n_nodes](),
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "input_dtype=", input_tokens.dtype,
            "token_transfer_fmt=", token_fmt_type.get_type_name(),
            "n_experts=", n_experts,
            "max_token_per_rank=", max_token_per_rank,
            "n_gpus_per_node=", n_gpus_per_node,
            "n_nodes=", n_nodes,
            "my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.dispatch_async",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var func = gpu_ctx.compile_function[dispatch_async]()

        comptime if use_shmem:
            var cached_module_key = String(t"EP_DISPATCH_INITED_DEV_{gpu_id}")

            # Don't initialize the module repeatedly
            if not _get_global_or_null(cached_module_key):
                shmem_module_init(func)
                global_cache_insert(
                    cached_module_key,
                    MutPointer[NoneType, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=1
                    ),
                )

        var send_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(send_ptrs[gpu_id])
        )
        var recv_ptrs_arr = pack_ptrs_array[.uint8](recv_ptrs, my_rank)
        var recv_count_ptrs_arr = pack_ptrs_array[.uint64](
            recv_count_ptrs, my_rank
        )
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        func._call_with_pack_checked(
            gpu_ctx,
            input_tokens,
            topk_ids,
            send_ptr,
            recv_ptrs_arr,
            recv_count_ptrs_arr,
            ep_counters,
            my_rank,
            host_args=(input_scales_fn,),
            config=GPUExecutionConfiguration(
                grid_dim=hw_info.sm_count,
                block_dim=hw_info.max_thread_block_size,
                attributes=pdl_launch_attributes(
                    PDLLevel.ON if n_ranks <= EP_PDL_MAX_RANKS else PDLLevel.OFF
                ),
            ),
        )


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Dispatch Wait
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_dispatch_wait_kernel_api[
    token_fmt_type: TokenFormat,
    RowOffsetsEngine: TensorEngine,
    ExpertIdsEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    AtomicCountersEngine: TensorEngine,
    //,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    ExpertLoadT: ExpertLoadSink = NullExpertLoad,
](
    token_handler: token_fmt_type,
    row_offsets: TileTensor[.uint32, Engine=RowOffsetsEngine, ...],
    expert_ids: TileTensor[.int32, Engine=ExpertIdsEngine, ...],
    src_info: TileTensor[.int32, Engine=SrcInfoEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    context: DeviceContext,
    num_input_tokens: Int = -1,
    expert_load: ExpertLoadT = NullExpertLoad(),
) raises:
    """Execute the Expert Parallelism dispatch completion kernel.

    This function launches the dispatch_wait_kernel from ep_comm.mojo to
    complete the token dispatch phase. It waits for all inter-device
    communication to complete, then organizes the received tokens into a
    format suitable for grouped matmul computation.

    Parameters:
        token_fmt_type: Token format type.
        RowOffsetsEngine: Storage engine backing the `row_offsets` tile.
        ExpertIdsEngine: Storage engine backing the `expert_ids` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        ExpertLoadT: Type of `expert_load`; the default `NullExpertLoad`
            compiles the counting away.

    Arguments:
        token_handler: Token handler. Wrapper for the output token tensor.
        row_offsets: Cumulative token counts for grouped matmul.
        expert_ids: Local expert IDs for grouped matmul.
        src_info: Source routing information for combine phase.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        atomic_counters: EP kernel synchronization counters.
        context: Device context pointer.
        num_input_tokens: Per-rank input token count for this layer. When >= 0
            enables the decode-fast-path grid sizing. Default `-1` keeps the
            full-`sm_count` grid for backwards compatibility.
        expert_load: Receives each local expert's routed-token count, for
            EPLB load statistics.
    """
    comptime n_local_experts = n_experts // (n_gpus_per_node * n_nodes)

    # Ensure this kernel only runs on GPU targets
    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    comptime assert (
        recv_ptrs.flat_rank == 1
    ), "Receive pointers must be a 1D tensor."
    comptime assert (
        recv_count_ptrs.flat_rank == 1
    ), "Receive count pointers must be a 1D tensor."

    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    comptime n_ranks = n_gpus_per_node * n_nodes
    comptime hw_info = gpu_ctx.default_device_info

    comptime dispatch_wait = dispatch_wait_kernel[
        hw_info.max_thread_block_size,
        row_offsets.LayoutType,
        expert_ids.LayoutType,
        src_info.LayoutType,
        hw_info.sm_count,
        n_experts,
        n_ranks,
        max_token_per_rank,
        token_fmt_type,
        token_recv=ep_token_recv[n_nodes](),
        ExpertLoadT=ExpertLoadT,
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "token_fmt_type=", token_fmt_type.get_type_name(),
            "n_experts=", n_experts,
            "max_token_per_rank=", max_token_per_rank,
            "n_gpus_per_node=", n_gpus_per_node,
            "n_nodes=", n_nodes,
            "my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.dispatch_wait",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var recv_buf_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(recv_ptrs[gpu_id])
        )
        var recv_count_ptr = MutPointer[UInt64, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(recv_count_ptrs[gpu_id])
        )
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        var smem_size = UInt32(token_fmt_type.dispatch_smem_size)
        var grid_dim_x: Int
        comptime if gpu_ctx.target.is_amd_gpu():
            if num_input_tokens >= 0:
                grid_dim_x = _ep_dispatch_wait_grid_dim(
                    num_input_tokens, n_local_experts, hw_info.sm_count
                )
            else:
                grid_dim_x = hw_info.sm_count
        else:
            grid_dim_x = hw_info.sm_count
        gpu_ctx.enqueue_function[dispatch_wait](
            token_handler,
            row_offsets,
            expert_ids,
            src_info,
            recv_buf_ptr,
            recv_count_ptr,
            ep_counters,
            my_rank,
            expert_load,
            execution_config=GridBlockLaunchConfig(
                grid_dim=grid_dim_x,
                block_dim=hw_info.max_thread_block_size,
                shared_mem_bytes=Int(smem_size),
            ),
        )


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Fused Dispatch
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_fused_dispatch_kernel_api[
    token_fmt_type: TokenFormat,
    dispatch_dtype: DType,
    RowOffsetsEngine: TensorEngine,
    ExpertIdsEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    TopkIdsEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    //,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool = False,
    use_shmem: Bool = (n_nodes > 1),
    allreduce_world_size: Int = 1,
    dispatch_warp_min_tokens: Int = -1,
    p2p_small_max_tokens: Int = EP_P2P_SMALL_MAX_TOKENS,
    ExpertLoadT: ExpertLoadSink = NullExpertLoad,
](
    token_handler: token_fmt_type,
    row_offsets: TileTensor[.uint32, Engine=RowOffsetsEngine, ...],
    expert_ids: TileTensor[.int32, Engine=ExpertIdsEngine, ...],
    src_info: TileTensor[.int32, Engine=SrcInfoEngine, ...],
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[
        mut=False, dispatch_dtype, Engine=InputTokensEngine, ...
    ],
    topk_ids: TileTensor[mut=False, .int32, Engine=TopkIdsEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    expert_load: ExpertLoadT = NullExpertLoad(),
) raises:
    """Execute the fused Expert Parallelism dispatch kernel at unit input scale.

    See the overload taking `input_scales_fn`.

    Parameters:
        token_fmt_type: Token format type.
        dispatch_dtype: Data type of the dispatched tokens.
        RowOffsetsEngine: Storage engine backing the `row_offsets` tile.
        ExpertIdsEngine: Storage engine backing the `expert_ids` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        TopkIdsEngine: Storage engine backing the `topk_ids` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        fused_shared_expert: Whether to pack shared expert inputs with
            routed experts' inputs.
        skip_a2a: Whether to skip the A2A communication. If true, we will only
            send tokens within the current device.
        use_shmem: Whether to enable SHMEM communication.
        allreduce_world_size: The world size of the allreduce operation. Only
            needed for skip_a2a. Used to calculate the workload distribution for
            the shared expert (if has one).
        dispatch_warp_min_tokens: From this many tokens a rank on, send
            one token per warp instead of one per CTA, and count each
            expert's rows with one shared-memory histogram pass at any count.
            Same bytes and receive layout. -1 (the default) keeps the stock
            send and count, as does every configuration but single-node NVFP4
            or MXFP8 without a fused shared expert.
        p2p_small_max_tokens: Up to this many tokens on every device, a
            single-node P2P dispatch with a fused shared expert on AMD GPUs
            runs the single-launch `p2p_small_dispatch_kernel` instead, and
            the steps it declines take the P2P prefill dispatch when
            `ep_p2p_prefill_on` holds; both need `atomic_counters` to end in
            the small path's words. Must match the combine's; 0 keeps the
            protocol kernels.
        ExpertLoadT: Type of `expert_load`; the default `NullExpertLoad`
            compiles the counting away.

    Arguments:
        token_handler: Token handler. Wrapper for the output token tensor.
        row_offsets: Row offsets for grouped matmul.
        expert_ids: Expert IDs for grouped matmul.
        src_info: Source routing information for combine phase.
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Tokens to dispatch to experts.
        topk_ids: Expert assignments from router.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        expert_load: Receives each local expert's routed-token count, for
            EPLB load statistics.
    """

    # Stands in for the input scales `has_input_scales=False` never reads.
    @inline(.always)
    def no_input_scales[dtype: DType](expert_id: Int) -> Scalar[dtype]:
        return Scalar[dtype](1)

    ep_fused_dispatch_kernel_api[
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        use_shmem,
        allreduce_world_size,
        has_input_scales=False,
        dispatch_warp_min_tokens=dispatch_warp_min_tokens,
        p2p_small_max_tokens=p2p_small_max_tokens,
        ExpertLoadT=ExpertLoadT,
    ](
        token_handler,
        row_offsets,
        expert_ids,
        src_info,
        atomic_counters,
        input_tokens,
        topk_ids,
        send_ptrs,
        recv_ptrs,
        recv_count_ptrs,
        context,
        no_input_scales,
        expert_load,
    )


@inline(.always)
def ep_fused_dispatch_kernel_api[
    token_fmt_type: TokenFormat,
    dispatch_dtype: DType,
    RowOffsetsEngine: TensorEngine,
    ExpertIdsEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    TopkIdsEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    InputScalesFnType: InputScalesFn,
    //,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool = False,
    use_shmem: Bool = (n_nodes > 1),
    allreduce_world_size: Int = 1,
    has_input_scales: Bool = True,
    dispatch_warp_min_tokens: Int = -1,
    p2p_small_max_tokens: Int = EP_P2P_SMALL_MAX_TOKENS,
    ExpertLoadT: ExpertLoadSink = NullExpertLoad,
    TraceBufT: TraceBuf = NullTrace,
    enable_trace: Bool = False,
](
    token_handler: token_fmt_type,
    row_offsets: TileTensor[.uint32, Engine=RowOffsetsEngine, ...],
    expert_ids: TileTensor[.int32, Engine=ExpertIdsEngine, ...],
    src_info: TileTensor[.int32, Engine=SrcInfoEngine, ...],
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[
        mut=False, dispatch_dtype, Engine=InputTokensEngine, ...
    ],
    topk_ids: TileTensor[mut=False, .int32, Engine=TopkIdsEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    input_scales_fn: InputScalesFnType,
    expert_load: ExpertLoadT = NullExpertLoad(),
    p2p_small_nv_use: Bool = False,
    trace_buf: TraceBufT = NullTrace(),
) raises:
    """Execute the fused Expert Parallelism dispatch kernel.

    This function launches the fused dispatch_kernel from ep_comm.mojo that
    combines both dispatch_async and dispatch_wait functionality in a single
    kernel launch. It distributes input tokens to expert devices based on
    top-k routing decisions, then waits for all tokens to arrive and
    aggregates them for grouped matmul computation.

    Parameters:
        token_fmt_type: Token format type.
        dispatch_dtype: Data type of the dispatched tokens.
        RowOffsetsEngine: Storage engine backing the `row_offsets` tile.
        ExpertIdsEngine: Storage engine backing the `expert_ids` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        TopkIdsEngine: Storage engine backing the `topk_ids` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        InputScalesFnType: The type of `input_scales_fn` (inferred).
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        fused_shared_expert: Whether to pack shared expert inputs with
            routed experts' inputs.
        skip_a2a: Whether to skip the A2A communication. If true, we will only
            send tokens within the current device.
        use_shmem: Whether to enable SHMEM communication.
        allreduce_world_size: The world size of the allreduce operation. Only
            needed for skip_a2a. Used to calculate the workload distribution for
            the shared expert (if has one).
        has_input_scales: Whether `input_scales_fn` supplies the input scale.
            The overload without `input_scales_fn` passes `False`.
        dispatch_warp_min_tokens: From this many tokens a rank on, send
            one token per warp instead of one per CTA, and count each
            expert's rows with one shared-memory histogram pass at any count.
            Same bytes and receive layout. -1 (the default) keeps the stock
            send and count, as does every configuration but single-node NVFP4
            or MXFP8 without a fused shared expert.
        p2p_small_max_tokens: Up to this many tokens on every device, a
            single-node P2P dispatch with a fused shared expert on AMD GPUs
            runs the single-launch `p2p_small_dispatch_kernel` instead, and
            the steps it declines take the P2P prefill dispatch when
            `ep_p2p_prefill_on` holds; both need `atomic_counters` to end in
            the small path's words. Must match the combine's; 0 keeps the
            protocol kernels.
        ExpertLoadT: Type of `expert_load`; the default `NullExpertLoad`
            compiles the counting away.
        TraceBufT: Trace-buffer implementation for the NVIDIA small
            dispatch. `NullTrace` (the default) compiles every stamp away.
        enable_trace: When `True`, the NVIDIA small dispatch records
            per-phase `%globaltimer` stamps into `trace_buf`.

    Arguments:
        token_handler: Token handler. Wrapper for the output token tensor.
        row_offsets: Row offsets for grouped matmul.
        expert_ids: Expert IDs for grouped matmul.
        src_info: Source routing information for combine phase.
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Tokens to dispatch to experts.
        topk_ids: Expert assignments from router.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        input_scales_fn: The input scales. It runs on the device, so it must
            copy what it captures.
        expert_load: Receives each local expert's routed-token count, for
            EPLB load statistics.
        trace_buf: Per-CTA `%globaltimer` slots when `enable_trace` is set;
            `NullTrace()` otherwise.
    """

    # Ensure this kernel only runs on GPU targets
    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    comptime assert dispatch_dtype == .bfloat16
    comptime assert (
        send_ptrs.flat_rank == 1
    ), "Send pointers must be a 1D tensor."

    # Ensure the shape for the input tensors are correct
    comptime assert (
        input_tokens.static_shape[1] == token_fmt_type.hid_dim
    ), "EP dispatch: input tokens shape doesn't match hidden size."
    comptime assert (
        topk_ids.static_shape[1] == token_fmt_type.top_k
    ), "EP dispatch: topk ids shape doesn't match top k."

    debug_assert[assert_mode="safe"](
        Int(input_tokens.dim(0)) <= max_token_per_rank,
        "Cannot dispatch EP kernel with ",
        input_tokens.dim(0),
        " input tokens when the maximum tokens per rank is ",
        max_token_per_rank,
    )

    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    # A decode step's tokens take the single-launch P2P small path when every
    # device holds few enough of them. The small kernel decides that from
    # every device's count, so it always runs; the protocol kernel runs only
    # when this device's count leaves the decision open or sends the step to
    # it, and returns at once when the small kernel took the step. That host
    # decision needs token counts within one of each other on every device
    # (tensor-parallel attention's even row split), so a device below the
    # bound knows the step is small; the graph opts in only then
    # (`EPConfig.uses_p2p_small_path`). The fused combine must follow, and
    # only a fused shared expert guarantees that: the split dispatch cannot
    # carry one, so it never pairs with this combine.
    comptime counter_words = type_of(atomic_counters).static_shape[0]
    comptime p2p_small_nv = token_fmt_type.supports_p2p_small_nv and ep_p2p_small_nv_on[
        n_experts,
        token_fmt_type.top_k,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        gpu_ctx.target.is_nvidia_gpu(),
        token_fmt_type.hid_dim,
        counter_words,
    ]()
    comptime if p2p_small_nv:
        if p2p_small_nv_use:
            # 768 threads keep 24 rows in flight a CTA (one warp a row) at the
            # same per-thread register budget; measured fastest on B200 at
            # decode shapes, and 1024 spills.
            comptime small_nv_threads = 768
            comptime small_nv_dispatch = p2p_small_nv_dispatch_kernel[
                dispatch_dtype,
                small_nv_threads,
                input_tokens.LayoutType,
                topk_ids.LayoutType,
                row_offsets.LayoutType,
                expert_ids.LayoutType,
                src_info.LayoutType,
                n_experts,
                n_gpus_per_node,
                max_token_per_rank,
                token_fmt_type,
                InputScalesFnType,
                has_input_scales,
                EP_P2P_SMALL_NV_MAX_TOKENS,
                InputTokensEngine=input_tokens.Engine,
                TopkIdsEngine=topk_ids.Engine,
                RowOffsetsEngine=row_offsets.Engine,
                ExpertIdsEngine=expert_ids.Engine,
                SrcInfoEngine=src_info.Engine,
                ExpertLoadT=ExpertLoadT,
                TraceBufT=TraceBufT,
                enable_trace=enable_trace,
            ]
            var small_nv_func = gpu_ctx.compile_function[small_nv_dispatch]()
            var small_nv_counters = EPLocalSyncCounters[n_experts](
                MutPointer[Int32, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(atomic_counters.unsafe_ptr())
                )
            )
            comptime hw_info = gpu_ctx.default_device_info
            small_nv_func._call_with_pack_checked(
                gpu_ctx,
                input_tokens,
                topk_ids,
                token_handler,
                row_offsets,
                expert_ids,
                src_info,
                pack_ptrs_array[.uint8](recv_ptrs, my_rank),
                small_nv_counters.get_p2p_small_ptr[counter_words](),
                small_nv_counters.get_combine_async_ptr(),
                my_rank,
                expert_load,
                trace_buf,
                host_args=(input_scales_fn,),
                config=GPUExecutionConfiguration(
                    grid_dim=hw_info.sm_count, block_dim=small_nv_threads
                ),
            )
            return

    comptime p2p_small = ep_p2p_small_on[
        n_experts,
        token_fmt_type.top_k,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        gpu_ctx.target.is_amd_gpu(),
        p2p_small_max_tokens,
        token_fmt_type.hid_dim,
        counter_words,
    ]()
    comptime p2p_small_counter_words = counter_words if p2p_small else 0
    comptime if p2p_small:
        # The combine cannot see the token format, so a format the small
        # dispatch cannot serve must not reach here with the words.
        comptime assert (
            token_fmt_type.dispatch_smem_size == 0
        ), "the P2P small path does not serve this dispatch format"
        comptime small_threads = 256
        var n_mine = Int(input_tokens.dim(0))
        comptime small_dispatch = p2p_small_dispatch_kernel[
            dispatch_dtype,
            small_threads,
            input_tokens.LayoutType,
            topk_ids.LayoutType,
            row_offsets.LayoutType,
            expert_ids.LayoutType,
            src_info.LayoutType,
            n_experts,
            n_gpus_per_node,
            max_token_per_rank,
            token_fmt_type,
            InputScalesFnType,
            fused_shared_expert,
            has_input_scales,
            p2p_small_max_tokens,
            InputTokensEngine=input_tokens.Engine,
            TopkIdsEngine=topk_ids.Engine,
            RowOffsetsEngine=row_offsets.Engine,
            ExpertIdsEngine=expert_ids.Engine,
            SrcInfoEngine=src_info.Engine,
            ExpertLoadT=ExpertLoadT,
        ]
        var small_func = gpu_ctx.compile_function[small_dispatch]()
        var small_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )
        var small_grid = 1
        if n_mine <= p2p_small_max_tokens:
            small_grid = min(
                n_gpus_per_node * p2p_small_max_tokens,
                n_gpus_per_node * (n_mine + 1),
            )
        small_func._call_with_pack_checked(
            gpu_ctx,
            input_tokens,
            topk_ids,
            token_handler,
            row_offsets,
            expert_ids,
            src_info,
            pack_ptrs_array[DType.uint8](recv_ptrs, my_rank),
            small_counters.get_p2p_small_ptr[counter_words](),
            my_rank,
            expert_load,
            host_args=(input_scales_fn,),
            config=GPUExecutionConfiguration(
                grid_dim=small_grid, block_dim=small_threads
            ),
        )
        if n_mine < p2p_small_max_tokens:
            return

    # The other steps take the P2P prefill dispatch, whose kernels return at
    # once on a step the small path took, so the protocol dispatch never
    # runs; the combine API pairs it with the partial-row combine.
    comptime if p2p_small and ep_p2p_prefill_on[
        n_experts, n_gpus_per_node, token_fmt_type.top_k
    ]():
        comptime warp_size = gpu_ctx.default_device_info.warp_size
        var n_tok = Int(input_tokens.dim(0))
        var pf_recv = pack_ptrs_array[DType.uint8](recv_ptrs, my_rank)
        var pf_words = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        ).get_p2p_small_ptr[counter_words]()
        comptime send = p2p_prefill_dispatch_send_kernel[
            dispatch_dtype,
            input_tokens.LayoutType,
            topk_ids.LayoutType,
            n_experts,
            n_gpus_per_node,
            max_token_per_rank,
            token_fmt_type,
            InputScalesFnType,
            fused_shared_expert,
            has_input_scales,
            InputTokensEngine=input_tokens.Engine,
            TopkIdsEngine=topk_ids.Engine,
        ]
        gpu_ctx.compile_function[send]()._call_with_pack_checked(
            gpu_ctx,
            input_tokens,
            topk_ids,
            token_handler,
            pf_recv,
            pf_words,
            my_rank,
            host_args=(input_scales_fn,),
            config=GPUExecutionConfiguration(
                grid_dim=max(min(n_gpus_per_node * n_tok // 4, 2048), 1),
                block_dim=warp_size,
            ),
        )
        comptime count = p2p_prefill_dispatch_count_kernel[
            256,
            n_experts,
            n_gpus_per_node,
            max_token_per_rank,
            token_fmt_type.msg_size(),
            token_fmt_type.top_k,
            token_fmt_type.topk_info_offset(),
        ]
        gpu_ctx.compile_function[count]()._call_with_pack_checked(
            gpu_ctx,
            pf_recv,
            pf_words,
            my_rank,
            config=GPUExecutionConfiguration(grid_dim=64, block_dim=256),
        )
        comptime place = p2p_prefill_dispatch_place_kernel[
            EP_P2P_PREFILL_PLACE_THREADS,
            row_offsets.LayoutType,
            expert_ids.LayoutType,
            src_info.LayoutType,
            n_experts,
            n_gpus_per_node,
            max_token_per_rank,
            token_fmt_type,
            fused_shared_expert,
            RowOffsetsEngine=row_offsets.Engine,
            ExpertIdsEngine=expert_ids.Engine,
            SrcInfoEngine=src_info.Engine,
            ExpertLoadT=ExpertLoadT,
        ]
        gpu_ctx.compile_function[place]()._call_with_pack_checked(
            gpu_ctx,
            token_handler,
            row_offsets,
            expert_ids,
            src_info,
            Int32(n_tok),
            pf_recv,
            pf_words,
            my_rank,
            expert_load,
            config=GPUExecutionConfiguration(
                grid_dim=max(min(n_gpus_per_node * n_tok // 2, 2048), 1),
                block_dim=EP_P2P_PREFILL_PLACE_THREADS,
            ),
        )
        return

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "token_fmt_type=", token_fmt_type.get_type_name(),
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    comptime if ep_local_on[
        skip_a2a,
        local_rows=token_fmt_type.local_rows,
    ]():
        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "ep.dispatch",
            Trace[TraceLevel.OP]._get_detail_str(description_fn),
            task_id=get_safe_task_id(context),
        ):
            comptime assert n_gpus_per_node * n_nodes == 1, (
                "the all-reduce mode gives each device a one-rank view, so"
                " `n_experts` counts its own experts"
            )
            ep_local_dispatch[
                n_experts,
                fused_shared_expert,
                allreduce_world_size,
                has_input_scales,
                ExpertLoadT=ExpertLoadT,
            ](
                token_handler,
                row_offsets,
                expert_ids,
                src_info,
                atomic_counters,
                input_tokens,
                topk_ids,
                send_ptrs,
                context,
                input_scales_fn,
                expert_load,
            )
        return

    _ep_fused_dispatch_protocol[
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        use_shmem,
        allreduce_world_size,
        has_input_scales,
        dispatch_warp_min_tokens,
        p2p_small_counter_words,
    ](
        token_handler,
        row_offsets,
        expert_ids,
        src_info,
        atomic_counters,
        input_tokens,
        topk_ids,
        send_ptrs,
        recv_ptrs,
        recv_count_ptrs,
        context,
        my_rank,
        input_scales_fn,
        expert_load,
    )


@inline(.always)
def _ep_fused_dispatch_protocol[
    token_fmt_type: TokenFormat,
    dispatch_dtype: DType,
    InputScalesFnType: InputScalesFn,
    ExpertLoadT: ExpertLoadSink,
    //,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool,
    use_shmem: Bool,
    allreduce_world_size: Int,
    has_input_scales: Bool,
    dispatch_warp_min_tokens: Int,
    p2p_small_counter_words: Int,
](
    token_handler: token_fmt_type,
    row_offsets: TileTensor[.uint32, ...],
    expert_ids: TileTensor[.int32, ...],
    src_info: TileTensor[.int32, ...],
    atomic_counters: TileTensor[.int32, ...],
    input_tokens: TileTensor[mut=False, dispatch_dtype, ...],
    topk_ids: TileTensor[mut=False, .int32, ...],
    send_ptrs: TileTensor[.uint64, ...],
    recv_ptrs: TileTensor[.uint64, ...],
    recv_count_ptrs: TileTensor[.uint64, ...],
    context: DeviceContext,
    my_rank: Int32,
    input_scales_fn: InputScalesFnType,
    expert_load: ExpertLoadT,
) raises:
    """Launches `dispatch_kernel`, the fused dispatch's protocol kernel.

    `ep_fused_dispatch_kernel_api` and `test_ep_local_allreduce` call it.
    Where `ep_local_on` holds, the API runs `ep_local_dispatch` instead, and
    the test checks that kernel against this one. `p2p_small_counter_words`
    is the element count of the counter buffer when the P2P small path is on
    (`ep_p2p_small_on`), or 0. `my_rank` is the rank of this device. The
    other parameters and arguments are as in the API.
    """
    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    comptime hw_info = gpu_ctx.default_device_info
    comptime n_ranks = n_gpus_per_node * n_nodes

    comptime fused_dispatch = dispatch_kernel[
        dispatch_dtype,
        hw_info.max_thread_block_size,
        input_tokens.LayoutType,
        topk_ids.LayoutType,
        row_offsets.LayoutType,
        expert_ids.LayoutType,
        src_info.LayoutType,
        hw_info.sm_count,
        n_experts,
        n_ranks,
        max_token_per_rank,
        n_gpus_per_node,  # p2p world size
        token_fmt_type,
        InputScalesFnType=InputScalesFnType,
        fused_shared_expert=fused_shared_expert,
        has_input_scales=has_input_scales,
        skip_a2a=skip_a2a,
        use_shmem=use_shmem,
        allreduce_world_size=allreduce_world_size,
        warp_min_tokens=dispatch_warp_min_tokens,
        token_recv=ep_token_recv[n_nodes](),
        p2p_small_counter_words=p2p_small_counter_words,
        InputTokensEngine=input_tokens.Engine,
        TopkIdsEngine=topk_ids.Engine,
        RowOffsetsEngine=row_offsets.Engine,
        ExpertIdsEngine=expert_ids.Engine,
        SrcInfoEngine=src_info.Engine,
        ExpertLoadT=ExpertLoadT,
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "token_fmt_type=", token_fmt_type.get_type_name(),
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.dispatch",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var smem_size = UInt32(token_fmt_type.dispatch_smem_size)
        var func = gpu_ctx.compile_function[fused_dispatch](
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                smem_size
            ),
        )

        comptime if use_shmem:
            var cached_module_key = String(
                "EP_FUSED_DISPATCH_INITED_DEV_", gpu_id
            )

            # Don't initialize the module repeatedly
            if not _get_global_or_null(cached_module_key):
                shmem_module_init(func)
                global_cache_insert(
                    cached_module_key,
                    MutPointer[NoneType, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=1
                    ),
                )

        var send_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(send_ptrs[gpu_id])
        )
        # Create inline arrays to store all the p2p accessible pointers
        var recv_ptrs_arr = pack_ptrs_array[
            DType.uint8, local_rank_only=skip_a2a
        ](recv_ptrs, my_rank)
        var recv_count_ptrs_arr = pack_ptrs_array[
            DType.uint64, local_rank_only=skip_a2a
        ](recv_count_ptrs, my_rank)
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        # Fused dispatch grid must satisfy both phases:
        #  - async: each token gets one comm SM, after n_signal_sms aux SMs.
        #  - wait: at least n_local_experts comm SMs + 1 aux SM for correctness.
        comptime n_local_experts = n_experts // (n_gpus_per_node * n_nodes)
        var num_input_tokens = Int(input_tokens.dim(0))
        var grid_dim_x: Int
        comptime if gpu_ctx.target.is_amd_gpu():
            grid_dim_x = _ep_dispatch_wait_grid_dim(
                num_input_tokens, n_local_experts, hw_info.sm_count
            )
        else:
            grid_dim_x = hw_info.sm_count
        func._call_with_pack_checked(
            gpu_ctx,
            input_tokens,
            topk_ids,
            token_handler,
            row_offsets,
            expert_ids,
            src_info,
            send_ptr,
            recv_ptrs_arr,
            recv_count_ptrs_arr,
            ep_counters,
            my_rank,
            expert_load,
            host_args=(input_scales_fn,),
            config=GPUExecutionConfiguration(
                grid_dim=grid_dim_x,
                block_dim=hw_info.max_thread_block_size,
                shared_mem_bytes=Int(smem_size),
                attributes=pdl_launch_attributes(PDLLevel.ON),
            ),
        )


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Combine Async
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_combine_async_kernel_api[
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    //,
    combine_dtype: DType,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    use_shmem: Bool = (n_nodes > 1),
    mx_msg: Bool = False,
    has_rank_flag: Bool = False,
](
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[
        mut=False, combine_dtype, Engine=InputTokensEngine, ...
    ],
    src_info: TileTensor[mut=False, .int32, Engine=SrcInfoEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
) raises:
    """Execute the Expert Parallelism combine kernel.

    This function launches the combine_async_kernel from ep_comm.mojo to
    initiate sending expert outputs back to their original devices. The kernel
    uses source routing information to determine destinations. This kernel might
    also filter out the shared expert's outputs and store them in a separate
    tensor. In multi-node scenarios, all the communication buffers need to be
    allocated using `shmem_malloc`.

    Parameters:
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        combine_dtype: Data type for tokens during combine phase.
        hidden_size: Model hidden dimension size.
        top_k: Number of experts each token was routed to.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can send.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        use_shmem: Whether to enable SHMEM communication.
        mx_msg: Send each token as MXFP8 (lossy, peer-to-peer only); the
            matching `ep_combine_wait_kernel_api` must take it too.
        has_rank_flag: Whether the caller reserved a dedicated rank-completion
            word per source rank in the receive-count buffer tail.

    Arguments:
        output_tokens: Output tokens for the shared experts.
        atomic_counters: EP kernel synchronization counters.
            Used to coordinate between different thread blocks.
        input_tokens: Expert output tokens to send back to original devices.
        src_info: Source routing information from dispatch phase.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
    """

    # Ensure this kernel only runs on GPU targets
    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    comptime assert (
        input_tokens.static_shape[1] == hidden_size
    ), "EP combine: input tokens shape doesn't match hidden size."
    comptime assert (
        send_ptrs.flat_rank == 1
    ), "Send pointers must be a 1D tensor."

    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    comptime hw_info = gpu_ctx.default_device_info
    comptime combine_msg_size = ep_mx_msg_bytes(
        hidden_size
    ) if mx_msg else hidden_size * size_of[combine_dtype]()
    comptime n_ranks = n_gpus_per_node * n_nodes

    comptime combine_async = combine_async_kernel[
        combine_dtype,
        hw_info.max_thread_block_size,
        input_tokens.LayoutType,
        src_info.LayoutType,
        hw_info.sm_count,
        top_k,
        n_experts,
        n_ranks,
        combine_msg_size,
        max_token_per_rank,
        n_gpus_per_node,
        use_shmem=use_shmem,
        mx_msg=mx_msg,
        has_rank_flag=has_rank_flag,
        InputTokensEngine=input_tokens.Engine,
        SrcInfoEngine=src_info.Engine,
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "combine_dtype=", combine_dtype,
            ";hidden_size=", hidden_size,
            ";top_k=", top_k,
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.combine",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var func = gpu_ctx.compile_function[combine_async]()

        comptime if use_shmem:
            var cached_module_key = String(t"EP_COMBINE_INITED_DEV_{gpu_id}")

            # Don't initialize the module repeatedly
            if not _get_global_or_null(cached_module_key):
                shmem_module_init(func)
                global_cache_insert(
                    cached_module_key,
                    MutPointer[NoneType, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=1
                    ),
                )

        # On one node `ep.init` allocates no combine send buffer and stores 0
        # for it; the combine kernels read the buffer only with `use_shmem`.
        var send_ptr = MutPointer[
            UInt8, MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        comptime if use_shmem:
            send_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(send_ptrs[gpu_id])
            )
        # Create inline arrays to store all the p2p accessible pointers
        var recv_ptrs_arr = pack_ptrs_array[.uint8](recv_ptrs, my_rank)
        var recv_count_ptrs_arr = pack_ptrs_array[.uint64](
            recv_count_ptrs, my_rank
        )
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        gpu_ctx.enqueue_function(
            func,
            input_tokens,
            src_info,
            send_ptr,
            recv_ptrs_arr,
            recv_count_ptrs_arr,
            ep_counters,
            my_rank,
            grid_dim=hw_info.sm_count,
            block_dim=hw_info.max_thread_block_size,
            attributes=pdl_launch_attributes(
                PDLLevel.ON if n_ranks <= EP_PDL_MAX_RANKS else PDLLevel.OFF
            ),
        )


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Combine Wait
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_combine_wait_kernel_api[
    AtomicCountersEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    StoreFnType: EPCombineStoreFn,
    //,
    combine_dtype: DType,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    has_rank_flag: Bool = False,
](
    num_tokens: Int,
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    store_fn: StoreFnType,
) raises:
    """Execute the Expert Parallelism combine completion kernel, unweighted.

    Each routed expert's output is stored on its own. See the overload taking
    `router_weights_fn`.

    Parameters:
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        StoreFnType: The type of `store_fn` (inferred).
        combine_dtype: Data type for tokens during combine phase.
        hidden_size: Model hidden dimension size.
        top_k: Number of experts each token was routed to.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can receive.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        has_rank_flag: Whether the producer published at SOURCE-RANK
            granularity, so the arrival is waited on in the receive-count
            buffer's rank-flag tail rather than on the per-expert grid.

    Arguments:
        num_tokens: Number of output tokens.
        atomic_counters: EP kernel synchronization counters.
            Used to coordinate between different thread blocks.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        store_fn: Stores the output tokens, called with
            `(token_idx, topk_idx, elem)`. It runs on the device, so it must
            copy what it captures.
    """

    # Stands in for the router weights `has_router_weights=False` never reads.
    @inline(.always)
    def no_router_weights[
        width: Int
    ](token_idx: Int, topk_id: Int) -> SIMD[.float32, width]:
        return SIMD[.float32, width](1)

    ep_combine_wait_kernel_api[
        combine_dtype,
        hidden_size,
        top_k,
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        has_router_weights=False,
        has_rank_flag=has_rank_flag,
    ](
        num_tokens,
        atomic_counters,
        recv_ptrs,
        recv_count_ptrs,
        context,
        store_fn,
        no_router_weights,
    )


@inline(.always)
def ep_combine_wait_kernel_api[
    AtomicCountersEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    StoreFnType: EPCombineStoreFn,
    RouterWeightsFnType: RouterWeightsFn,
    //,
    combine_dtype: DType,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    has_router_weights: Bool = True,
    mx_msg: Bool = False,
    has_rank_flag: Bool = False,
](
    num_tokens: Int,
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    store_fn: StoreFnType,
    router_weights_fn: RouterWeightsFnType,
) raises:
    """Execute the Expert Parallelism combine completion kernel.

    This function launches the combine_wait_kernel from ep_comm.mojo to
    complete the token combine phase. It waits for all inter-device
    communication to complete, then computes the weighted sum of routed
    expert outputs for each token.

    Parameters:
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        StoreFnType: The type of `store_fn` (inferred).
        RouterWeightsFnType: The type of `router_weights_fn` (inferred).
        combine_dtype: Data type for tokens during combine phase.
        hidden_size: Model hidden dimension size.
        top_k: Number of experts each token was routed to.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can receive.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        has_router_weights: Whether the routed expert outputs are weighted by
            `router_weights_fn` and summed. The overload without
            `router_weights_fn` passes `False`.
        mx_msg: The messages are MXFP8, as `ep_combine_async_kernel_api`
            sent them with `mx_msg`.
        has_rank_flag: Whether the producer published at SOURCE-RANK
            granularity, so the arrival is waited on in the receive-count
            buffer's rank-flag tail rather than on the per-expert grid.

    Arguments:
        num_tokens: Number of output tokens.
        atomic_counters: EP kernel synchronization counters.
            Used to coordinate between different thread blocks.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        store_fn: Stores the output tokens. Called with `(token_idx, elem)`
            when `has_router_weights`, and with
            `(token_idx, topk_idx, elem)` otherwise. It runs on the device,
            so it must copy what it captures.
        router_weights_fn: The router weights. It runs on the device, so it
            must copy what it captures.
    """

    # Ensure this kernel only runs on GPU targets
    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    comptime assert (
        recv_ptrs.flat_rank == 1
    ), "Receive pointers must be a 1D tensor."
    comptime assert (
        recv_count_ptrs.flat_rank == 1
    ), "Receive count pointers must be a 1D tensor."

    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    comptime hw_info = gpu_ctx.default_device_info
    comptime combine_msg_size = ep_mx_msg_bytes(
        hidden_size
    ) if mx_msg else hidden_size * size_of[combine_dtype]()
    comptime n_ranks = n_gpus_per_node * n_nodes

    comptime combine_wait = combine_wait_kernel[
        combine_dtype,
        hw_info.max_thread_block_size,
        hw_info.sm_count,
        top_k,
        n_experts,
        n_ranks,
        combine_msg_size,
        max_token_per_rank,
        StoreFnType,
        RouterWeightsFnType,
        has_router_weights,
        mx_msg=mx_msg,
        has_rank_flag=has_rank_flag,
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "combine_dtype=", combine_dtype,
            ";hidden_size=", hidden_size,
            ";top_k=", top_k,
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.combine_wait",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var recv_buf_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(recv_ptrs[gpu_id])
        )
        var recv_count_ptr = MutPointer[UInt64, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(recv_count_ptrs[gpu_id])
        )
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        # Size the grid with the device vector width: in host code a bare
        # simd_width_of resolves for the host CPU (32 bf16 lanes on AVX-512 vs
        # 8 on the GPU).
        comptime dst_simd_width = simd_width_of[
            combine_dtype, target=default_accelerator()
        ]()
        comptime n_chunks_per_tok = hidden_size // (
            hw_info.warp_size * dst_simd_width
        )
        comptime n_warps_per_block = (
            hw_info.max_thread_block_size // hw_info.warp_size
        )
        var grid_dim_x = _ep_combine_wait_grid_dim(
            num_tokens,
            n_chunks_per_tok,
            n_warps_per_block,
            hw_info.sm_count,
        )
        gpu_ctx.enqueue_function[combine_wait](
            Int32(num_tokens),
            recv_buf_ptr,
            recv_count_ptr,
            ep_counters,
            my_rank,
            execution_config=pdl_launch_config(
                grid_dim=grid_dim_x,
                block_dim=hw_info.max_thread_block_size,
                pdl_level=PDLLevel.ON if n_ranks
                <= EP_PDL_MAX_RANKS else PDLLevel.OFF,
            ),
            host_args=(store_fn, router_weights_fn),
        )


# ===-----------------------------------------------------------------------===#
# Expert Parallelism Fused Combine
# ===-----------------------------------------------------------------------===#


@inline(.always)
def ep_fused_combine_kernel_api[
    combine_dtype: DType,
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    StoreFnType: EPCombineStoreFn,
    //,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool = False,
    skip_a2a: Bool = False,
    use_shmem: Bool = (n_nodes > 1),
    allreduce_world_size: Int = 1,
    p2p_small_max_tokens: Int = EP_P2P_SMALL_MAX_TOKENS,
    *,
    # The output goes through `store_fn`, so there is no output tile to infer
    # the engine from.
    OutputTokensEngine: TensorEngine = DefaultEngine[element_width=1],
](
    num_tokens: Int,
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[
        mut=False, combine_dtype, Engine=InputTokensEngine, ...
    ],
    src_info: TileTensor[mut=False, .int32, Engine=SrcInfoEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    store_fn: StoreFnType,
    topk_ids_p: Optional[ImmPointer[Int32, ImmUnsafeUntrackedOrigin]] = None,
) raises:
    """Execute the fused Expert Parallelism combine kernel, unweighted.

    Each routed expert's output is stored on its own. See the overload taking
    `router_weights_fn`.

    Parameters:
        combine_dtype: Data type for tokens during combine phase.
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        StoreFnType: The type of `store_fn` (inferred).
        hidden_size: Model hidden dimension size.
        top_k: Number of experts each token was routed to.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can receive.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        fused_shared_expert: Whether to add shared expert outputs to the
            combined routed expert outputs.
        skip_a2a: Whether to skip the A2A communication. If true, we will only
            send tokens within the current device.
        use_shmem: Whether to enable SHMEM communication.
        allreduce_world_size: The world size of the allreduce operation. Only
            needed for skip_a2a. Used to calculate the workload distribution for
            the shared expert (if has one).
        p2p_small_max_tokens: Up to this many tokens on every device, a
            single-node P2P combine with a fused shared expert on AMD GPUs
            runs the single-launch `p2p_small_combine_kernel` instead, and
            the steps it declines take the partial-row combine when
            `ep_p2p_prefill_on` holds; both need `atomic_counters` to end in
            the small path's words. Must match the dispatch's; 0 keeps the
            protocol kernels.
        OutputTokensEngine: Storage engine backing the output tokens tile.

    Arguments:
        num_tokens: Number of output tokens.
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Expert output tokens to send back.
        src_info: Source routing information from dispatch phase.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        store_fn: Stores the output tokens, called with
            `(token_idx, topk_idx, elem)`. It runs on the device, so it must
            copy what it captures.
        topk_ids_p: Pointer to the top-k IDs for each token, only required if
            skip_a2a is True.
    """

    # Stands in for the router weights `has_router_weights=False` never reads.
    @inline(.always)
    def no_router_weights[
        width: Int
    ](token_idx: Int, topk_id: Int) -> SIMD[.float32, width]:
        return SIMD[.float32, width](1)

    ep_fused_combine_kernel_api[
        hidden_size,
        top_k,
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        use_shmem,
        allreduce_world_size,
        has_router_weights=False,
        p2p_small_max_tokens=p2p_small_max_tokens,
        OutputTokensEngine=OutputTokensEngine,
    ](
        num_tokens,
        atomic_counters,
        input_tokens,
        src_info,
        send_ptrs,
        recv_ptrs,
        recv_count_ptrs,
        context,
        store_fn,
        no_router_weights,
        topk_ids_p,
    )


@inline(.always)
def ep_fused_combine_kernel_api[
    combine_dtype: DType,
    AtomicCountersEngine: TensorEngine,
    InputTokensEngine: TensorEngine,
    SrcInfoEngine: TensorEngine,
    SendPtrsEngine: TensorEngine,
    RecvPtrsEngine: TensorEngine,
    RecvCountPtrsEngine: TensorEngine,
    StoreFnType: EPCombineStoreFn,
    RouterWeightsFnType: RouterWeightsFn,
    //,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool = False,
    skip_a2a: Bool = False,
    use_shmem: Bool = (n_nodes > 1),
    allreduce_world_size: Int = 1,
    has_router_weights: Bool = True,
    p2p_small_max_tokens: Int = EP_P2P_SMALL_MAX_TOKENS,
    *,
    # The output goes through `store_fn`, so there is no output tile to infer
    # the engine from.
    OutputTokensEngine: TensorEngine = DefaultEngine[element_width=1],
](
    num_tokens: Int,
    atomic_counters: TileTensor[.int32, Engine=AtomicCountersEngine, ...],
    input_tokens: TileTensor[
        mut=False, combine_dtype, Engine=InputTokensEngine, ...
    ],
    src_info: TileTensor[mut=False, .int32, Engine=SrcInfoEngine, ...],
    send_ptrs: TileTensor[.uint64, Engine=SendPtrsEngine, ...],
    recv_ptrs: TileTensor[.uint64, Engine=RecvPtrsEngine, ...],
    recv_count_ptrs: TileTensor[.uint64, Engine=RecvCountPtrsEngine, ...],
    context: DeviceContext,
    store_fn: StoreFnType,
    router_weights_fn: RouterWeightsFnType,
    topk_ids_p: Optional[ImmPointer[Int32, ImmUnsafeUntrackedOrigin]] = None,
) raises:
    """Execute the fused Expert Parallelism combine kernel.

    This function launches the fused combine_kernel from ep_comm.mojo that
    combines both combine_async and combine_wait functionality in a single
    kernel launch. It sends expert outputs back to their original devices,
    then waits for all transfers to complete and computes the weighted sum
    of routed expert outputs for each token.

    Parameters:
        combine_dtype: Data type for tokens during combine phase.
        AtomicCountersEngine: Storage engine backing the `atomic_counters` tile.
        InputTokensEngine: Storage engine backing the `input_tokens` tile.
        SrcInfoEngine: Storage engine backing the `src_info` tile.
        SendPtrsEngine: Storage engine backing the `send_ptrs` tile.
        RecvPtrsEngine: Storage engine backing the `recv_ptrs` tile.
        RecvCountPtrsEngine: Storage engine backing the `recv_count_ptrs` tile.
        StoreFnType: The type of `store_fn` (inferred).
        RouterWeightsFnType: The type of `router_weights_fn` (inferred).
        hidden_size: Model hidden dimension size.
        top_k: Number of experts each token was routed to.
        n_experts: Total experts across all devices.
        max_token_per_rank: Maximum tokens any device can receive.
        n_gpus_per_node: GPUs per physical node.
        n_nodes: Number of physical nodes.
        fused_shared_expert: Whether to add shared expert outputs to the
            combined routed expert outputs.
        skip_a2a: Whether to skip the A2A communication. If true, we will only
            send tokens within the current device.
        use_shmem: Whether to enable SHMEM communication.
        allreduce_world_size: The world size of the allreduce operation. Only
            needed for skip_a2a. Used to calculate the workload distribution for
            the shared expert (if has one).
        has_router_weights: Whether the routed expert outputs are weighted by
            `router_weights_fn` and summed. The overload without
            `router_weights_fn` passes `False`.
        p2p_small_max_tokens: Up to this many tokens on every device, a
            single-node P2P combine with a fused shared expert on AMD GPUs
            runs the single-launch `p2p_small_combine_kernel` instead, and
            the steps it declines take the partial-row combine when
            `ep_p2p_prefill_on` holds; both need `atomic_counters` to end in
            the small path's words. Must match the dispatch's; 0 keeps the
            protocol kernels.
        OutputTokensEngine: Storage engine backing the output tokens tile.

    Arguments:
        num_tokens: Number of output tokens.
        atomic_counters: EP kernel synchronization counters.
        input_tokens: Expert output tokens to send back.
        src_info: Source routing information from dispatch phase.
        send_ptrs: Send buffer pointers for each local GPU.
        recv_ptrs: Receive buffer pointers for each local GPU.
        recv_count_ptrs: Receive count buffer pointers for each local GPU.
        context: Device context pointer.
        store_fn: Stores the combined output tokens. Called with
            `(token_idx, elem)` when `has_router_weights`, and with
            `(token_idx, topk_idx, elem)` otherwise. It runs on the device,
            so it must copy what it captures.
        router_weights_fn: The router weights. It runs on the device, so it
            must copy what it captures.
        topk_ids_p: Pointer to the top-k IDs for each token, only required if
            skip_a2a is True.
    """

    # Ensure this kernel only runs on GPU targets
    comptime assert context.target.is_gpu(), "EP is only supported on GPU."
    # Ensure the shape for the tensors are correct
    comptime assert (
        input_tokens.static_shape[1] == hidden_size
    ), "EP combine: input tokens shape doesn't match hidden size."
    comptime assert (
        send_ptrs.flat_rank == 1
    ), "Send pointers must be a 1D tensor."

    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    var my_rank = Int32(gpu_id)

    comptime if n_nodes > 1:
        my_rank = Int32(shmem_my_pe())

    comptime assert not (
        skip_a2a and use_shmem
    ), "skip_a2a and use_shmem cannot be True at the same time."
    comptime if skip_a2a:
        if not topk_ids_p:
            raise "topk_ids_p is required when skip_a2a is True."

    # Pairs with the P2P small path in `ep_fused_dispatch_kernel_api`: on the
    # steps it takes, `p2p_small_nv_dispatch_kernel` writes this kernel's
    # `src_info` and per-(expert, rank) counters too, so the protocol combine
    # below runs unchanged.
    comptime counter_words = type_of(atomic_counters).static_shape[0]

    comptime p2p_small = ep_p2p_small_on[
        n_experts,
        top_k,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        gpu_ctx.target.is_amd_gpu(),
        p2p_small_max_tokens,
        hidden_size,
        counter_words,
    ]()
    comptime p2p_small_counter_words = counter_words if p2p_small else 0
    comptime if p2p_small:
        if num_tokens <= p2p_small_max_tokens:
            comptime small_threads = 256
            comptime small_combine = p2p_small_combine_kernel[
                combine_dtype,
                small_threads,
                input_tokens.LayoutType,
                src_info.LayoutType,
                top_k,
                n_gpus_per_node,
                max_token_per_rank,
                StoreFnType,
                RouterWeightsFnType,
                has_router_weights,
                fused_shared_expert,
                p2p_small_max_tokens,
                InputTokensEngine=input_tokens.Engine,
                SrcInfoEngine=src_info.Engine,
            ]
            var small_func = gpu_ctx.compile_function[small_combine]()
            var small_counters = EPLocalSyncCounters[n_experts](
                MutPointer[Int32, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(atomic_counters.unsafe_ptr())
                )
            )
            small_func._call_with_pack_checked(
                gpu_ctx,
                input_tokens,
                src_info,
                Int32(num_tokens),
                pack_ptrs_array[DType.uint8](recv_ptrs, my_rank),
                small_counters.get_p2p_small_ptr[counter_words](),
                my_rank,
                host_args=(store_fn, router_weights_fn),
                config=GPUExecutionConfiguration(
                    grid_dim=128, block_dim=small_threads
                ),
            )
            if num_tokens < p2p_small_max_tokens:
                return

    # Every other step with the small path enabled sends one partial row per
    # (token, device) instead of one row per top-k slot; see
    # `p2p_prefill_combine_kernel`. Its kernels return at once on a step the
    # small path took, so the protocol combine never runs.
    comptime p2p_prefill = p2p_small and ep_p2p_prefill_on[
        n_experts, n_gpus_per_node, top_k
    ]()
    comptime assert (
        not p2p_prefill or has_router_weights
    ), "the partial-row combine needs router weights"
    comptime if p2p_prefill:
        comptime prefill_threads = 256
        var prefill_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )
        var prefill_recv = pack_ptrs_array[DType.uint8](recv_ptrs, my_rank)
        comptime prep = p2p_prefill_combine_prep_kernel[
            prefill_threads,
            src_info.LayoutType,
            top_k,
            n_experts,
            n_gpus_per_node,
            max_token_per_rank,
            RouterWeightsFnType,
            SrcInfoEngine=src_info.Engine,
        ]
        gpu_ctx.compile_function[prep]()._call_with_pack_checked(
            gpu_ctx,
            src_info,
            Int32(num_tokens),
            prefill_recv,
            prefill_counters.get_p2p_small_ptr[counter_words](),
            my_rank,
            host_args=(router_weights_fn,),
            config=GPUExecutionConfiguration(
                grid_dim=128, block_dim=prefill_threads
            ),
        )
        comptime for phase in range(2):
            comptime reduce = p2p_prefill_combine_kernel[
                combine_dtype,
                prefill_threads,
                input_tokens.LayoutType,
                top_k,
                n_gpus_per_node,
                max_token_per_rank,
                StoreFnType,
                fused_shared_expert,
                phase,
                InputTokensEngine=input_tokens.Engine,
            ]
            gpu_ctx.compile_function[reduce]()._call_with_pack_checked(
                gpu_ctx,
                input_tokens,
                Int32(num_tokens),
                prefill_recv,
                prefill_counters.get_p2p_small_ptr[counter_words](),
                my_rank,
                host_args=(store_fn,),
                config=GPUExecutionConfiguration(
                    grid_dim=256, block_dim=prefill_threads
                ),
            )
        return

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "combine_dtype=", combine_dtype,
            ";hidden_size=", hidden_size,
            ";top_k=", top_k,
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    comptime if ep_local_on[
        skip_a2a,
        has_router_weights=has_router_weights,
    ]():
        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "ep.combine",
            Trace[TraceLevel.OP]._get_detail_str(description_fn),
            task_id=get_safe_task_id(context),
        ):
            comptime assert n_gpus_per_node * n_nodes == 1, (
                "the all-reduce mode gives each device a one-rank view, so"
                " `n_experts` counts its own experts"
            )
            ep_local_combine[
                top_k, n_experts, fused_shared_expert, allreduce_world_size
            ](
                num_tokens,
                atomic_counters,
                input_tokens,
                src_info,
                recv_ptrs,
                context,
                store_fn,
                router_weights_fn,
                topk_ids_p.value(),
            )
        return

    _ep_fused_combine_protocol[
        hidden_size,
        top_k,
        n_experts,
        max_token_per_rank,
        n_gpus_per_node,
        n_nodes,
        fused_shared_expert,
        skip_a2a,
        use_shmem,
        allreduce_world_size,
        has_router_weights,
        p2p_small_counter_words,
    ](
        num_tokens,
        atomic_counters,
        input_tokens,
        src_info,
        send_ptrs,
        recv_ptrs,
        recv_count_ptrs,
        context,
        my_rank,
        store_fn,
        router_weights_fn,
        topk_ids_p,
    )


@inline(.always)
def _ep_fused_combine_protocol[
    combine_dtype: DType,
    StoreFnType: EPCombineStoreFn,
    RouterWeightsFnType: RouterWeightsFn,
    //,
    hidden_size: Int,
    top_k: Int,
    n_experts: Int,
    max_token_per_rank: Int,
    n_gpus_per_node: Int,
    n_nodes: Int,
    fused_shared_expert: Bool,
    skip_a2a: Bool,
    use_shmem: Bool,
    allreduce_world_size: Int,
    has_router_weights: Bool,
    p2p_small_counter_words: Int,
](
    num_tokens: Int,
    atomic_counters: TileTensor[.int32, ...],
    input_tokens: TileTensor[mut=False, combine_dtype, ...],
    src_info: TileTensor[mut=False, .int32, ...],
    send_ptrs: TileTensor[.uint64, ...],
    recv_ptrs: TileTensor[.uint64, ...],
    recv_count_ptrs: TileTensor[.uint64, ...],
    context: DeviceContext,
    my_rank: Int32,
    store_fn: StoreFnType,
    router_weights_fn: RouterWeightsFnType,
    topk_ids_p: Optional[ImmPointer[Int32, ImmUnsafeUntrackedOrigin]],
) raises:
    """Launches `combine_kernel`, the fused combine's protocol kernel.

    `ep_fused_combine_kernel_api` and `test_ep_local_allreduce` call it.
    Where `ep_local_on` holds, the API runs `ep_local_combine` instead, and
    the test checks that kernel against this one. `p2p_small_counter_words`
    is the element count of the counter buffer when the P2P small path is on
    (`ep_p2p_small_on`), or 0. `my_rank` is the rank of this device. The
    other parameters and arguments are as in the API.
    """
    var gpu_ctx = context
    var gpu_id = Int(gpu_ctx.device().id)
    comptime hw_info = gpu_ctx.default_device_info
    comptime combine_msg_size = hidden_size * size_of[combine_dtype]()
    comptime n_ranks = n_gpus_per_node * n_nodes

    comptime fused_combine = combine_kernel[
        combine_dtype,
        hw_info.max_thread_block_size,
        input_tokens.LayoutType,
        src_info.LayoutType,
        hw_info.sm_count,
        top_k,
        n_experts,
        n_ranks,
        combine_msg_size,
        max_token_per_rank,
        n_gpus_per_node,
        StoreFnType,
        RouterWeightsFnType,
        has_router_weights,
        fused_shared_expert=fused_shared_expert,
        skip_a2a=skip_a2a,
        use_shmem=use_shmem,
        allreduce_world_size=allreduce_world_size,
        p2p_small_counter_words=p2p_small_counter_words,
        InputTokensEngine=input_tokens.Engine,
        SrcInfoEngine=src_info.Engine,
    ]

    @inline(.always)
    def description_fn() {imm} -> String:
        # fmt: off
        return String(
            "combine_dtype=", combine_dtype,
            ";hidden_size=", hidden_size,
            ";top_k=", top_k,
            ";n_experts=", n_experts,
            ";max_token_per_rank=", max_token_per_rank,
            ";n_gpus_per_node=", n_gpus_per_node,
            ";n_nodes=", n_nodes,
            ";my_rank=", my_rank,
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "ep.combine",
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        var func = gpu_ctx.compile_function[fused_combine]()

        comptime if use_shmem:
            var cached_module_key = String(
                "EP_FUSED_COMBINE_INITED_DEV_", gpu_id
            )

            # Don't initialize the module repeatedly
            if not _get_global_or_null(cached_module_key):
                shmem_module_init(func)
                global_cache_insert(
                    cached_module_key,
                    MutPointer[NoneType, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=1
                    ),
                )

        # On one node `ep.init` allocates no combine send buffer and stores 0
        # for it; the combine kernels read the buffer only with `use_shmem`.
        var send_ptr = MutPointer[
            UInt8, MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        comptime if use_shmem:
            send_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(send_ptrs[gpu_id])
            )
        # Create inline arrays to store all the p2p accessible pointers
        var recv_ptrs_arr = pack_ptrs_array[
            DType.uint8, local_rank_only=skip_a2a
        ](recv_ptrs, my_rank)
        var recv_count_ptrs_arr = pack_ptrs_array[
            DType.uint64, local_rank_only=skip_a2a
        ](recv_count_ptrs, my_rank)
        var ep_counters = EPLocalSyncCounters[n_experts](
            MutPointer[Int32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(atomic_counters.unsafe_ptr())
            )
        )

        # Fused combine grid must satisfy:
        #  - async send_tokens_back: one block per expert (n_experts iterations
        #    with stride grid_dim.x), so any grid >= 1 is correct.
        #  - wait + reduce: needs num_tokens * n_chunks_per_tok work units
        #    distributed across n_warps_per_block * (grid_dim - 1) warps.
        # Take the max to be safe; cap at sm_count.
        # Size the grid with the device vector width: in host code a bare
        # simd_width_of resolves for the host CPU (32 bf16 lanes on AVX-512 vs
        # 8 on the GPU).
        comptime dst_simd_width = simd_width_of[
            combine_dtype, target=default_accelerator()
        ]()
        comptime n_chunks_per_tok = hidden_size // (
            hw_info.warp_size * dst_simd_width
        )
        comptime n_warps_per_block = (
            hw_info.max_thread_block_size // hw_info.warp_size
        )
        var num_input_tokens = Int(input_tokens.dim(0))
        var grid_dim_x: Int
        comptime if gpu_ctx.target.is_amd_gpu():
            grid_dim_x = _ep_combine_wait_grid_dim(
                num_input_tokens,
                n_chunks_per_tok,
                n_warps_per_block,
                hw_info.sm_count,
            )
        else:
            grid_dim_x = hw_info.sm_count
        func._call_with_pack_checked(
            gpu_ctx,
            input_tokens,
            src_info,
            Int32(num_tokens),
            send_ptr,
            recv_ptrs_arr,
            recv_count_ptrs_arr,
            ep_counters,
            topk_ids_p,
            my_rank,
            host_args=(store_fn, router_weights_fn),
            config=GPUExecutionConfiguration(
                grid_dim=grid_dim_x,
                block_dim=hw_info.max_thread_block_size,
                attributes=pdl_launch_attributes(PDLLevel.ON),
            ),
        )
