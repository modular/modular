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

"""Expert Parallelism (EP) Communication Configuration."""

import os
from dataclasses import dataclass
from typing import Any, Literal

from max.driver import (
    accelerator_api,
    get_virtual_device_api,
    is_virtual_device_mode,
)
from max.dtype import DType
from max.nn.quant_config import QuantConfig
from max.support.math import ceildiv

# We always use two groups of SHMEM shared memory buffers to avoid race
# conditions between the dispatch and combine phases of Expert Parallelism
# communication.
#
# Expert Parallelism consists of two sequential phases, each with two kernels:
# 1. Dispatch phase: Route tokens to experts on different GPUs
#    - dispatch_async_kernel: Initiates token transfer
#    - dispatch_wait_kernel: Ensures current GPU received all tokens from other
#      GPUs
# 2. Combine phase: Return expert outputs to original GPUs
#    - combine_async_kernel: Initiates expert output transfer
#    - combine_wait_kernel: Ensures current GPU received all expert outputs
#
# When dispatch_wait_kernel completes on the current GPU, it only guarantees that
# THIS GPU has received all tokens. Other GPUs may still be writing to their
# dispatch buffers or reading their own receive buffers. Therefore, we cannot
# safely reuse dispatch phase buffers for the combine phase.
#
# We use dedicated buffers for each phase. When combine_wait_kernel completes, it
# guarantees all GPUs have at least started their combine_async_kernel, which implies
# they've finished their dispatch_wait_kernel. Only then is it safe to reuse the
# dispatch buffers for the next iteration.
NUM_GROUPS = 2

NVSHMEM_EP_BACKEND = "nvshmem"
"""The name of the built-in EP backend."""

EP_COMBINE_MX_MIN_TOKENS = 2048
"""Step size, in tokens across all ranks, from which a model that asks for an
MXFP8 combine sends it; below it the combine is latency-bound and stays exact."""


@dataclass
class EPConfig:
    """Configuration for Expert Parallelism (EP) communication.

    .. note::

       The EP kernel requires ``n_gpus_per_node * n_nodes >= 2``.
       :func:`max.nn.ep.check_supported` accepts a one-device mesh when
       ``n_gpus_per_node == 1``, so that a rank-local simulation can run
       one rank's share of the exchange on one GPU. A real deployment on
       one single-GPU node passes that check but fails at Mojo kernel
       compile (``constraint failed``) after 2-3 minutes. For single-GPU
       MoE, build the MoE block without an EP config and use
       ``ShardingStrategy.tensor_parallel(1)``.
    """

    dispatch_dtype: DType
    """Data type used for dispatching tokens to experts."""

    combine_dtype: DType
    """Data type used for combining expert outputs."""

    hidden_size: int
    """Size of the hidden dimension in the model."""

    top_k: int
    """Number of top experts to route each token to."""

    n_experts: int
    """Total number of experts in the model."""

    max_tokens_per_rank: int
    """Maximum number of tokens processed per GPU rank."""

    n_gpus_per_node: int
    """Number of GPUs available per node."""

    n_nodes: int
    """Total number of nodes in the distributed setup."""

    node_id: int = -1
    """ID of the current node, which EP init finds."""

    backend: str = NVSHMEM_EP_BACKEND
    """The token exchange's backend, :data:`NVSHMEM_EP_BACKEND` or the name
    of an alternate backend that :mod:`max.nn.ep_backend` registers."""

    dispatch_quant_config: QuantConfig | None = None
    """Quantization configuration used for dispatch token quantization."""

    nvfp4_dyn_global_scales: bool = False
    """Quantize each NVFP4 dispatch token against its own global scale.

    Instead of the checkpoint's static input scale, the dispatch kernel first
    reduces each token's absolute max, then quantizes the token against
    ``2688 / rowmax``. The scale's BF16 inverse travels with the token, and
    the dispatch outputs gain ``output_rowwise_scales`` -- one per received
    row, directly after the block scales -- so a received row dequantizes as
    ``fp4 * block_scale * rowwise_scale``. Requires NVFP4 dispatch.
    """

    fused_shared_expert: bool = False
    """Whether to fuse the shared expert computation with the routed experts."""

    shared_expert_side_stream: Literal["pre", "post"] | None = None
    """Runs the unfused shared expert of an ``nvfp4_dyn_global_scales`` model
    on a side stream so it overlaps the EP collectives.

    The per-token NVFP4 dispatch has no async split, so without this its
    shared expert runs inline and serializes with the dispatch. ``"pre"``
    issues it before the dispatch, ``"post"`` before the combine. Requires
    ``nvfp4_dyn_global_scales``; the other dispatch paths already overlap it.
    """

    fuse_ffn_combine_send: bool = False
    """Fuse the combine send into the MoE FFN's own epilogue.

    The FFN's down-projection epilogue scatters each finished row straight
    into the owning rank's receive buffer and releases the arrival signal
    itself, so the FFN's output is never staged in a local tensor: the
    ``(max_recv_tokens, hidden_size)`` buffer the unfused chain has to
    materialize -- the largest single activation in the MoE region -- is not
    allocated. The caller drops its ``combine_async`` and goes straight to
    the wait, which reads only the symmetric receive buffers.

    Opt-in per model rather than always-on: the send pays for itself at
    prefill-scale tokens per expert and is neutral below, so it is a recipe
    choice rather than a universal default. Incompatible with
    ``use_allreduce`` (no peer buffers to write) and with
    ``fused_shared_expert`` (which keeps the shared expert's rows in the very
    tensor being elided); both raise rather than degrade silently.
    """

    moe_dim: int = 0
    """Intermediate width of the routed experts' FFN, when the model provides
    it. A config that gives it gets the fused MoE counters' reserve in its EP
    sync-counter buffers. It does not request the fused MoE: see
    :attr:`fused_moe`."""

    fused_moe: bool = False
    """Whether EP init sets up the backend's one-launch fused MoE. A ModuleV3
    pipeline sets it from ``MODULAR_EP_FUSED_MOE=1``, which the legacy
    ``EPCommInitializer`` reads itself."""

    fused_moe_ready: bool = False
    """Whether EP init set up the backend's one-launch fused MoE for this
    configuration: it was requested and the backend serves the
    configuration. Layers whose experts the fused op serves then run
    dispatch, FFN and combine as one launch."""

    use_allreduce: bool = False
    """Whether to use allreduce for the cross-device communication."""

    tokens_split_evenly: bool = False
    """Whether every device holds within one token of every other at each EP
    step, as tensor-parallel attention's even reduce-scatter leaves them. The
    P2P small path needs it: each device decides from its own count whether
    the protocol kernels run, so devices with unrelated counts (data-parallel
    attention) would disagree and hang."""

    max_batch_size: int = 0
    """Decode concurrency cap sizing the AMD MXFP4 preb direct grid.y on the
    decode bands. 0 disables (full-stride fallback)."""

    combine_mx_min_tokens: int = 0
    """Steps of at least this many tokens across all ranks send the combine
    back as MXFP8 (E4M3 values with an E8M0 scale per 32 elements), about half
    the bytes of bfloat16, at some accuracy cost. 0 keeps every combine exact.
    Only the split ``ep_combine_async`` / ``ep_combine_wait`` path on a single
    node takes it."""

    # EPLB parameters (used only when eplb_enabled is True)
    eplb_enabled: bool = False
    """When true, the exchange's graph inputs include each GPU's ``log2phy``
    and ``logcnt`` maps (:attr:`max.nn.ep.EPBuffers.eplb`)."""

    num_moe_layers: int = 0
    """Number of MoE layers; sizes the per layer EPLB buffer. """

    max_replicas: int = 1
    """Largest replica count across all (layer, logical) cells. Also the trailing dim of log2phy."""

    eplb_router_folded: bool = False
    """When true, the router's expert-indexed weights are stored in physical
    slot order, so the router emits physical expert ids and dispatch skips
    the EPLB remap. Only valid for a placement that is a pure permutation
    (``max_replicas == 1``)."""

    eplb_count_expert_load: bool = False
    """When true, the exchange's graph inputs include one ``[num_moe_layers,
    n_local_experts]`` uint64 tally per GPU
    (:attr:`max.nn.ep.EPBuffers.expert_load`), and every dispatch adds each
    local expert slot's routed-token count to the row of its MoE layer. The
    tally is a running total the engine reads and differences on the host.
    Independent of ``eplb_enabled``: a static placement can be profiled
    too."""

    eplb_phy2log_plan: Any = None
    """Optional pre-computed EPLB plan (phy2log numpy array, shape
    [num_moe_layers, num_phy]). Only ModuleV2 models read it: when non-None,
    the legacy ``EPBatchManager`` picks it up at construction time so that
    MoE.shard sees the plan during the model's first __init__ pass (no
    re-shard needed). :mod:`max.nn.ep` does not read it.
    """

    # In EPConfig, alongside n_experts / num_moe_layers / max_replicas:

    num_logical_experts: int = 0
    """Number of logical experts per layer. When EPLB is disabled this equals
    ``n_experts``. When EPLB is enabled, ``n_experts`` is inflated to the
    physical slot count and this preserves the original logical count, which
    is the leading dim of ``log2phy`` / ``logcnt``."""

    @property
    def uses_p2p_small_path(self) -> bool:
        """Whether the EP buffers carry the P2P small path's flags and words.

        The EP kernels take the small path for decode-sized steps on a single
        node without allreduce: on AMD with a fused shared expert, evenly split
        tokens and a dispatch format other than NVFP4; on NVIDIA only when
        ``MAX_DSV41_EP_P2P_SMALL=1`` opts in, without a fused shared expert and
        with an MX dispatch format other than NVFP4. The GPU vendor is the
        graph's target (see :func:`_ep_targets_amd`), not the host's. The
        remaining terms mirror ``ep_p2p_small_on`` and ``ep_p2p_small_nv_on``
        in ``ep.mojo``, so the buffers are sized for the small path only when
        the kernels will take it.
        """
        if _ep_p2p_small_nv_selected():
            return (
                not self.fused_shared_expert
                and not self.use_allreduce
                and self.n_nodes == 1
                and self.n_gpus_per_node <= _EP_MAX_GPUS_PER_NODE
                and self.max_tokens_per_rank >= 2 * _EP_P2P_SMALL_NV_MAX_TOKENS
                and self.n_experts // self.n_gpus_per_node <= 256
                and self.top_k <= 12
                and (
                    self.n_gpus_per_node
                    * _EP_P2P_SMALL_NV_MAX_TOKENS
                    * self.top_k
                    * 4
                    <= 28672
                )
                and self.hidden_size % 512 == 0
                and self.dispatch_quant_config is not None
                and self.dispatch_quant_config.is_mx
                and not self.dispatch_quant_config.is_nvfp4
            )
        return (
            self.fused_shared_expert
            and self.tokens_split_evenly
            and not (
                self.dispatch_quant_config is not None
                and self.dispatch_quant_config.is_nvfp4
            )
            and not self.use_allreduce
            and self.n_nodes == 1
            and self.n_gpus_per_node <= _EP_MAX_GPUS_PER_NODE
            and self.max_tokens_per_rank >= _EP_P2P_SMALL_MAX_TOKENS
            and self.n_experts // self.n_gpus_per_node + 1 < 256
            and self.top_k * _EP_P2P_SMALL_MAX_TOKENS * 4
            <= _EP_P2P_SMALL_COMBINE_BYTES
            and self.hidden_size % _EP_P2P_SMALL_HIDDEN_MULTIPLE == 0
            and _ep_targets_amd()
        )

    def estimate_memory_usage(self) -> int:
        """Estimate the EP communication memory usage per device per buffer group.

        Returns:
            Estimated memory usage in bytes per device per buffer group.
        """
        return estimate_ep_memory_usage(
            hidden_size=self.hidden_size,
            dispatch_dtype=self.dispatch_dtype,
            combine_dtype=self.combine_dtype,
            max_tokens_per_rank=self.max_tokens_per_rank,
            n_experts=self.n_experts,
            n_nodes=self.n_nodes,
            n_gpus_per_node=self.n_gpus_per_node,
            top_k=self.top_k,
            use_allreduce=self.use_allreduce,
            p2p_small=self.uses_p2p_small_path,
            dispatch_element_dtype=(
                self.dispatch_quant_config.mx_element_dtype
                if self.dispatch_quant_config is not None
                and self.dispatch_quant_config.is_mx
                else None
            ),
        )

    def get_max_recv_tokens(self) -> int:
        """Get the maximum number of tokens that can be received by a single device."""
        n_ranks = self.n_gpus_per_node * self.n_nodes
        n_local_experts = self.n_experts // n_ranks
        if self.use_allreduce:
            return self.max_tokens_per_rank * min(n_local_experts, self.top_k)
        else:
            return self.max_tokens_per_rank * min(
                self.n_experts, n_ranks * self.top_k
            )

    def _max_recv_tokens_per_expert(self, alignment: int = 32) -> int:
        """Returns the most tokens one local expert can receive.

        Rounded up to a multiple of ``alignment``, so every rank can route all
        of its tokens to it. The default alignment gives the per-expert A-scale slot stride of
        the MX grouped matmul, which the MX dispatch ops derive the same way
        from their EP geometry.
        """
        # The allreduce backend routes within one device, so its dispatch ops
        # see a single rank (`_ep_common_parameters`).
        n_ranks = (
            1 if self.use_allreduce else self.n_gpus_per_node * self.n_nodes
        )
        return (
            ceildiv(self.max_tokens_per_rank * n_ranks, alignment) * alignment
        )

    def __post_init__(self):
        if self.num_logical_experts == 0:
            self.num_logical_experts = self.n_experts

        if self.eplb_count_expert_load and self.num_moe_layers < 1:
            raise ValueError(
                "eplb_count_expert_load needs num_moe_layers to size the tally"
            )

        if self.dispatch_dtype != DType.bfloat16:
            if self.dispatch_quant_config is None:
                raise ValueError(
                    "dispatch_quant_config must be specified when dispatch_dtype is not bfloat16"
                )

            if self.dispatch_dtype.is_float8():
                if not self.dispatch_quant_config.input_scale.is_block:
                    raise NotImplementedError(
                        "Only block-wise quantization is supported for float8_e4m3fn and float8_e4m3fnuz"
                    )

            elif self.dispatch_dtype in (DType.uint8, DType.float4_e2m1fn):
                if not (
                    self.dispatch_quant_config.is_fp4
                    or self.dispatch_quant_config.is_mxfp6
                ):
                    raise ValueError(
                        "dispatch_quant_config must be an FP4 or MXFP6 configuration when dispatch_dtype is uint8 or float4_e2m1fn"
                    )

            else:
                raise ValueError(
                    f"Unsupported dispatch dtype: {self.dispatch_dtype}"
                )

        if self.nvfp4_dyn_global_scales and (
            self.dispatch_quant_config is None
            or not self.dispatch_quant_config.is_nvfp4
        ):
            raise ValueError(
                "nvfp4_dyn_global_scales requires an NVFP4 dispatch_quant_config"
            )

        if self.shared_expert_side_stream is not None and (
            not self.nvfp4_dyn_global_scales or self.use_allreduce
        ):
            raise ValueError(
                "shared_expert_side_stream requires nvfp4_dyn_global_scales"
                " and no use_allreduce; the other EP paths already overlap"
                " the shared expert"
            )

        if self.use_allreduce and (
            self.n_nodes > 1 or self.backend != NVSHMEM_EP_BACKEND
        ):
            raise ValueError(
                "Using allreduce as communication backend is not supported"
                " with multi-node or alternate EP"
            )

        if self.combine_mx_min_tokens > 0 and (
            self.n_nodes > 1
            or self.use_allreduce
            or self.fused_shared_expert
            or self.fuse_ffn_combine_send
            or self.combine_dtype != DType.bfloat16
        ):
            raise ValueError(
                "combine_mx_min_tokens needs a single-node, all-to-all"
                " bfloat16 combine without a fused shared expert or the fused"
                " FFN combine send"
            )

        if self.n_nodes > 1:
            # Multi-node EP initializes NVSHMEM via MPI at kernel launch time.
            # A common misconfiguration is setting ep_size larger than the number
            # of GPUs actually assigned to this pod/node — e.g. ep_size=8 but the
            # container only receives 1 GPU. This makes n_nodes=8, triggering NVSHMEM
            # for a phantom 8-node cluster that doesn't exist, and fails with
            # NVSHMEMX_ERROR_INTERNAL (status:1).
            #
            # Multi-node launches via mpirun always set OMPI_COMM_WORLD_SIZE (the
            # only MPI launcher used in this codebase — see utils/bmpirun.sh).
            if (
                self.backend == NVSHMEM_EP_BACKEND
                and "OMPI_COMM_WORLD_SIZE" not in os.environ
            ):
                ep_size = self.n_gpus_per_node * self.n_nodes
                raise ValueError(
                    f"ep_size={ep_size} with {self.n_gpus_per_node} GPU(s) on"
                    f" this node implies {self.n_nodes}-node multi-node EP, which"
                    f" requires NVSHMEM initialized via MPI — but"
                    f" OMPI_COMM_WORLD_SIZE is not set. For a single-node"
                    f" deployment set ep_size={self.n_gpus_per_node} (the number"
                    f" of GPUs on this node)."
                )


def _ep_targets_amd() -> bool:
    """Returns whether the EP graph's devices are AMD GPUs.

    A graph's ``DeviceRef`` carries no vendor; the devices it compiles for
    do. A compile-only export (``gen_mef --virtual-target-arch``) targets
    its virtual devices whatever GPU the builder has, so their API decides;
    otherwise the attached accelerator does.
    """
    if is_virtual_device_mode():
        # Callers may name the virtual API after the Mojo target vendor, as
        # the precompile record run does with `--target-accelerator=amdgpu`.
        return get_virtual_device_api() in ("hip", "amdgpu", "amd")
    return accelerator_api() == "hip"


def estimate_ep_memory_usage(
    *,
    hidden_size: int,
    dispatch_dtype: DType,
    combine_dtype: DType,
    max_tokens_per_rank: int,
    n_experts: int,
    n_nodes: int,
    n_gpus_per_node: int,
    top_k: int,
    use_allreduce: bool = False,
    p2p_small: bool = False,
    dispatch_element_dtype: DType | None = None,
) -> int:
    """Estimate the EP communication memory usage per device per buffer group.

    This is a standalone function so it can be called both through
    :meth:`EPConfig.estimate_memory_usage`, which EP init calls on a
    fully-validated ``EPConfig``, and from
    memory estimators that only need the numeric fields.

    Args:
        hidden_size: Model hidden dimension.
        dispatch_dtype: Data type used for dispatching tokens to experts.
        combine_dtype: Data type used for combining expert outputs.
        max_tokens_per_rank: Maximum tokens per GPU rank.
        n_experts: Total number of routed experts.
        n_nodes: Total number of nodes in the distributed setup.
        n_gpus_per_node: Number of GPUs available per node.
        top_k: Number of experts each token is routed to.
        use_allreduce: Whether allreduce is used for cross-device communication.
            The EP kernels then route tokens within each device, so ``ep.init``
            sizes the buffers for that device's experts on one rank.
        p2p_small: Whether the single-node receive buffers carry the P2P small
            path's flags (see :attr:`EPConfig.uses_p2p_small_path`).
        dispatch_element_dtype: The logical element dtype behind a packed
            ``uint8`` dispatch dtype (see
            :attr:`~max.nn.quant_config.QuantConfig.mx_element_dtype`). ``uint8``
            alone cannot say whether the bytes are FP4 or FP6, and the two pack
            to different widths, so sizing needs the element type. For a
            float8 dispatch dtype it marks MXFP8, whose rows carry E8M0 block
            scales. ``None`` for formats whose dtype already identifies them.

    Returns:
        Total estimated memory usage in bytes per device per buffer group.
    """

    def _n_elems_to_bytes(dtype: DType, n_elems: int) -> int:
        if dtype == DType.uint8 and dispatch_element_dtype in (
            DType.float6_e2m3fn,
            DType.float6_e3m2fn,
        ):
            return n_elems * 3 // 4 + n_elems // 32
        if dtype in (DType.uint8, DType.float4_e2m1fn):
            # Account for the scales. For NVFP4 format, every 16 FP4 elements
            # share one FP8 scale factor. The size of the scales is one eighth
            # of the size of the FP4 quants (8 bits / (16 * 4 bits)).
            return int(n_elems // 2 * dtype.size_in_bytes * 1.125)
        if dtype.is_float8() and dispatch_element_dtype is not None:
            # MXFP8: each row carries one E8M0 scale per 32 elements.
            return n_elems + n_elems // 32
        return n_elems * dtype.size_in_bytes

    if use_allreduce:
        # What `_ep_common_parameters` gives `ep.init` under allreduce.
        n_experts //= n_gpus_per_node
        n_gpus_per_node = n_nodes = 1
    d_token_size = _n_elems_to_bytes(dispatch_dtype, hidden_size)
    dispatch_send_buf_size = max_tokens_per_rank * d_token_size
    c_token_size = hidden_size * combine_dtype.size_in_bytes
    combine_recv_buf_size = top_k * max_tokens_per_rank * c_token_size
    if n_nodes == 1:
        # A device receives each token once, plus a token index per (expert,
        # token). The combine sends straight into each device's receive buffer,
        # so there is no combine send buffer.
        dispatch_recv_buf_size = (
            n_gpus_per_node * max_tokens_per_rank * d_token_size
            + n_experts * max_tokens_per_rank * _EP_TOKEN_INDEX_BYTES
        )
        if p2p_small:
            dispatch_header, combine_header = _ep_p2p_header_bytes(
                n_experts, n_gpus_per_node, max_tokens_per_rank, top_k
            )
            dispatch_recv_buf_size += dispatch_header
            combine_recv_buf_size += combine_header
        combine_send_buf_size = 0
    else:
        dispatch_recv_buf_size = n_experts * max_tokens_per_rank * d_token_size
        combine_send_buf_size = (
            max_tokens_per_rank
            * c_token_size
            * min(n_experts, n_gpus_per_node * n_nodes * top_k)
        )

    return (
        dispatch_send_buf_size
        + dispatch_recv_buf_size
        + combine_send_buf_size
        + combine_recv_buf_size
    )


def calculate_ep_max_tokens_per_rank(
    *,
    max_batch_input_tokens: int,
    ep_size: int,
    data_parallel_degree: int,
    use_allreduce: bool = False,
    n_gpus_per_node: int | None = None,
) -> int:
    """Calculate the maximum number of tokens per rank for EP communication.

    Derives the tensor parallelism degree from ``ep_size`` and
    ``data_parallel_degree``, then divides the batch tokens accordingly.
    When TP > 1, attention scatters tokens across ranks so each rank
    holds fewer tokens for the subsequent EP dispatch/combine phases.

    Args:
        max_batch_input_tokens: Maximum number of input tokens per batch.
        ep_size: Expert parallelism size (total number of GPUs across nodes).
        data_parallel_degree: Degree of data parallelism.
        use_allreduce: Is allreduce-backed expert parallelism enabled.
        n_gpus_per_node: GPUs on each node. Attention runs within a node, so
            across nodes the tensor parallelism degree is this over the data
            parallelism degree rather than ``ep_size`` over it.

    Returns:
        Maximum tokens per rank for EP communication buffers.
    """
    if use_allreduce:
        return max_batch_input_tokens
    attention_gpus = ep_size if n_gpus_per_node is None else n_gpus_per_node
    tp_size = max(1, attention_gpus // data_parallel_degree)
    # Match the ceiling-biased ragged binning in ops.reducescatter.sum: when
    # max_batch_input_tokens is not divisible by tp_size, the first
    # (max_batch_input_tokens % tp_size) ranks receive
    # ceil(max_batch_input_tokens / tp_size) tokens, so the EP per-rank cap
    # must be ceil, not floor — otherwise the dispatch kernel rejects the
    # largest shard (see ep.mojo dispatch assertion).
    return ceildiv(max_batch_input_tokens, tp_size)


_EP_TOKEN_INDEX_BYTES = 32
"""Bytes of one token index in a single-node EP dispatch receive buffer.
Mirrors ``EP_TOKEN_INDEX_BYTES`` in ``ep_comm.mojo``."""


_EP_MAX_GPUS_PER_NODE = 8
"""Mirrors ``MAX_GPUS_PER_NODE`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_MAX_TOKENS = 32
"""Mirrors ``EP_P2P_SMALL_MAX_TOKENS`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_WORDS = 8
"""Int32 words the P2P small path owns at the end of an EP sync-counter
buffer. Mirrors ``EP_P2P_SMALL_WORDS`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_DISPATCH_BYTES = 4096
"""Mirrors ``EP_P2P_SMALL_DISPATCH_BYTES`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_COMBINE_BYTES = 4096
"""Mirrors ``EP_P2P_SMALL_COMBINE_BYTES`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_NV_MAX_TOKENS = 144
"""Mirrors ``EP_P2P_SMALL_NV_MAX_TOKENS`` in ``ep_comm.mojo``."""

_EP_P2P_SMALL_NV_DISPATCH_BYTES = 65536
"""Mirrors ``EP_P2P_SMALL_NV_DISPATCH_BYTES`` in ``ep_comm.mojo``."""


def _ep_p2p_small_nv_selected() -> bool:
    """Returns whether ``MAX_DSV41_EP_P2P_SMALL=1`` is set for NVIDIA."""
    requested = os.environ.get("MAX_DSV41_EP_P2P_SMALL", "0").lower() in (
        "1",
        "true",
        "yes",
    )
    return requested and not _ep_targets_amd()


_EP_P2P_SMALL_HIDDEN_MULTIPLE = 64 * 16
"""Mirrors ``EP_P2P_SMALL_HIDDEN_MULTIPLE`` in ``ep_comm.mojo``."""


def _ep_p2p_header_bytes(
    n_experts: int, n_ranks: int, max_tokens_per_rank: int, top_k: int
) -> tuple[int, int]:
    """Returns the header bytes before the P2P receive buffers.

    Mirrors ``ep_p2p_dispatch_header_bytes`` and
    ``ep_p2p_combine_header_bytes`` in ``ep_comm.mojo``: the small path's
    flags, and the prefill scratch when ``ep_p2p_prefill_on`` holds.
    """
    if _ep_p2p_small_nv_selected():
        return _EP_P2P_SMALL_NV_DISPATCH_BYTES, 0
    dispatch = _EP_P2P_SMALL_DISPATCH_BYTES
    combine = _EP_P2P_SMALL_COMBINE_BYTES
    prefill_on = (
        top_k % 4 == 0
        and top_k > n_ranks
        and top_k & (top_k - 1) == 0
        and n_experts // n_ranks + 1 < 128
    )
    if prefill_on:
        n_local = n_experts // n_ranks
        dispatch += (
            ceildiv(
                2 * _EP_MAX_GPUS_PER_NODE * max_tokens_per_rank * 4
                + 2 * n_local * 4,
                256,
            )
            * 256
        )
        per_src = max_tokens_per_rank * top_k
        combine += (
            ceildiv(
                n_ranks * per_src * 4
                + 256
                + n_ranks * per_src * 8
                + n_ranks * max_tokens_per_rank * 4,
                256,
            )
            * 256
        )
    return dispatch, combine


_EP_LOCAL_SYNC_RESERVED_WORDS = 262144
"""Int32 words (1 MiB) reserved for the fused MegaMoE counters at the end of
each EP sync-counter buffer of a config that gives ``moe_dim``. Mirrors
``EP_LOCAL_SYNC_RESERVED_WORDS`` in ``ep_comm.mojo``; the fused path asserts
that its counters fit."""


def _ep_fused_moe_requested() -> bool:
    """Returns whether ``MODULAR_EP_FUSED_MOE=1`` asks for the fused MoE.

    The flag asks EP init to set up the backend's one-launch fused MoE.
    Internal and off by default; the backend decides whether it serves the
    configuration.
    """
    return os.environ.get("MODULAR_EP_FUSED_MOE", "0") == "1"
