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
"""Expert-parallel forward pass for MoE layers.

Provides :func:`forward_moe_sharded_layers`, the single entry point for
running EP-sharded layers (EP MoE *or* DP replicated MLP) in the
forward pass.  Internally it checks whether the shards are EP-enabled
MoE and dispatches to the EP-specific logic; otherwise it falls back to
:func:`forward_sharded_layers`.

The caller is responsible for calling
:meth:`EPBatchManager.fetch_buffers` before invoking this function.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import cast

from max.dtype import DType
from max.graph import TensorValue, ops

from ..layer import Module
from ..transformer.distributed_transformer import forward_sharded_layers
from .moe import MoE

# Stream selector for the shared expert. Stream 0 is the default (routed/EP)
# stream; binding the shared expert to a side stream lets it run concurrently
# with the routed-expert dispatch/combine.
_SHARED_EXPERT_STREAM_ID = 1


def _shared_experts_on_side_stream(
    shards: Sequence[Module], xs: Sequence[TensorValue]
) -> list[TensorValue]:
    """Runs the replicated shared expert on a dedicated side stream.

    Wraps the per-device shared-expert forwards in a single ``mo.sequence``
    (via :func:`~max.graph.ops.side_stream`) tagged with the side-stream id. The
    graph compiler binds the whole region to a per-device side-stream
    device-context view and inserts the boundary cross-stream synchronization,
    so the shared expert overlaps the routed-expert dispatch/combine on the main
    stream. Because the region is not isolated-from-above, the body captures each
    shard's weights directly from the enclosing scope -- no subgraph, weight
    placeholderization, or dim rebinding is required.

    Args:
        shards: Per-device sharded shared-expert modules, aligned with ``xs``.
        xs: Per-device inputs; one shared-expert output is returned per input,
            in the same order.
    """
    shard_list = list(shards)
    x_list = [TensorValue(x) for x in xs]

    def body(*ins: TensorValue) -> list[TensorValue]:
        return [shard(x) for shard, x in zip(shard_list, ins, strict=True)]

    return ops.side_stream(
        x_list,
        body,
        result_types=[x.type for x in x_list],
        stream_id=_SHARED_EXPERT_STREAM_ID,
    )


def _compute_shared_experts(
    moe_shards: list[MoE],
    xs: list[TensorValue],
    device_idxs: Sequence[int],
) -> list[TensorValue | None]:
    """Returns the shared-expert output for each device index in ``device_idxs``.

    Honors ``MODULAR_OVERLAP_SHARED_EXPERT`` (default on): when enabled, runs the
    replicated shared expert on a side stream that overlaps the routed-expert
    path; when ``0``, runs it inline on the default stream (baseline for A/B
    comparison). The returned list is aligned with ``device_idxs``. The element
    type is widened to ``TensorValue | None`` so callers can splice the result
    directly into the per-device ``shared_outs`` list (which is ``None`` on
    devices that skip the shared expert).
    """
    if os.environ.get("MODULAR_OVERLAP_SHARED_EXPERT", "1") == "0":
        return [moe_shards[i].shared_experts(xs[i]) for i in device_idxs]
    return [
        *_shared_experts_on_side_stream(
            [moe_shards[i].shared_experts for i in device_idxs],
            [xs[i] for i in device_idxs],
        )
    ]


def _layer_idx(
    layer_idx_per_device: list[TensorValue] | None, device_id: int
) -> TensorValue | None:
    return layer_idx_per_device[device_id] if layer_idx_per_device else None


def _ep_forward(
    moe_shards: list[MoE],
    xs: list[TensorValue],
    layer_idx_per_device: list[TensorValue] | None = None,
) -> list[TensorValue]:
    """Runs the EP MoE forward pass using multi-device dispatch and combine.

    Uses single multi-device graph ops for both dispatch and combine,
    with per-shard gate and local expert compute in between:
    gate -> multi-device dispatch -> local compute -> multi-device combine.

    Returns:
        outputs: One output tensor per shard.
    """
    all_topk_ids: list[TensorValue] = []
    all_router_weights: list[TensorValue] = []
    all_input_scales: list[TensorValue | None] = []
    device_ids: list[int] = []

    batch_mgr = moe_shards[0].ep_batch_manager
    for shard, x in zip(moe_shards, xs, strict=True):
        router_idx, router_weight = shard.gate(x)
        all_topk_ids.append(ops.cast(router_idx, DType.int32))
        all_router_weights.append(router_weight)
        all_input_scales.append(shard._ep_dispatch_input_scales())
        device_ids.append(shard.devices[0].id)

    # Collect non-None scales into a list (all-or-nothing for NVFP4).
    scales: list[TensorValue] | None = None
    if all_input_scales[0] is not None:
        scales = [s for s in all_input_scales if s is not None]

    # When the model has an unfused shared expert and non-allreduce EP, split
    # the per-device dispatch and combine into async launch + wait and run the
    # shared-expert subgraph in the gap. It reads only ``x`` and has no data
    # dependency on dispatch, so the graph compiler can schedule it
    # concurrently with the EP comms on each device's stream.
    has_unfused_shared = (
        moe_shards[0].has_shared_experts
        and not batch_mgr.config.fused_shared_expert
    )
    # Per-token NVFP4 global scales exist only on the fused dispatch.
    overlap_shared_expert = (
        has_unfused_shared
        and not batch_mgr.config.use_allreduce
        and not batch_mgr.config.nvfp4_dyn_global_scales
    )

    # One-launch fused EP MoE, once EP init set it up (``fused_moe_ready``).
    # Replaces dispatch, the local FFN and the combine with ONE launch per
    # device that returns the token-indexed routed output. All-or-nothing per
    # layer (every rank must run the same protocol); any shard it cannot serve
    # keeps the shipping chain below.
    #
    # Exclusive-launch contract: the fused grid is one persistent CTA per SM
    # and was qualified with nothing co-resident, so the shared expert runs
    # INLINE on the default stream (never ``ops.side_stream``) and serializes
    # with the fused launch. The shipping path below keeps its side stream.
    if batch_mgr.config.fused_moe_ready and all(
        shard._can_fuse_megaffn_ep() for shard in moe_shards
    ):
        fused_outputs: list[TensorValue] = []
        for i, (shard, x) in enumerate(zip(moe_shards, xs, strict=True)):
            shared = shard.shared_experts(x) if has_unfused_shared else None
            out = shard._ep_fused_forward(
                x,
                all_topk_ids[i],
                all_router_weights[i],
                _layer_idx(layer_idx_per_device, device_ids[i]),
            )
            if shared is not None:
                out += shared
            fused_outputs.append(out.cast(x.dtype))
        return fused_outputs

    shared_outs: list[TensorValue | None] | None = None

    if batch_mgr.config.use_allreduce:
        # launch per-device dispatch since they don't need to do cross-device
        # communication.
        all_dispatch_results = []
        for i, (shard, x) in enumerate(zip(moe_shards, xs, strict=True)):
            shard_mgr = shard.ep_batch_manager
            dispatch_result = shard_mgr.ep_dispatch(
                x,
                all_topk_ids[i],
                device_ids[i],
                input_scales=scales[i] if scales is not None else None,
                layer_idx=_layer_idx(layer_idx_per_device, device_ids[i]),
            )
            all_dispatch_results.append(dispatch_result)
        if has_unfused_shared:
            # All devices hold the same ``x`` (TP attention replicates the
            # input). The caller AllReduces the per-device combine outputs in
            # ``_post_mlp``, so adding ``shared_experts(x)`` on every device
            # would multiply the shared contribution by ``n_devices`` after
            # the reduction. Add it on device 0 only so ``AllReduce.sum``
            # recovers a single copy.
            (shared_dev0,) = _compute_shared_experts(moe_shards, xs, [0])
            shared_outs = [
                shared_dev0 if i == 0 else None for i in range(len(moe_shards))
            ]
    elif overlap_shared_expert:
        # Per-device async dispatch so we can interleave the shared-expert
        # subgraph between launch and wait.
        for i, (shard, x) in enumerate(zip(moe_shards, xs, strict=True)):
            shard.ep_batch_manager.ep_dispatch_async(
                x,
                all_topk_ids[i],
                device_ids[i],
                input_scales=scales[i] if scales is not None else None,
            )
        shared_outs = _compute_shared_experts(
            moe_shards, xs, range(len(moe_shards))
        )
        all_dispatch_results = [
            shard.ep_batch_manager.ep_dispatch_wait(
                device_ids[i],
                _layer_idx(layer_idx_per_device, device_ids[i]),
            )
            for i, shard in enumerate(moe_shards)
        ]
    else:
        # The per-token NVFP4 dispatch has no async split, so its shared
        # expert runs inline and serializes with dispatch. Opt in to the side
        # stream, issued before dispatch ("pre") or before the combine
        # ("post"), so it overlaps the collectives.
        dyn_shared_side = (
            batch_mgr.config.shared_expert_side_stream
            if has_unfused_shared and batch_mgr.config.nvfp4_dyn_global_scales
            else None
        )
        if dyn_shared_side == "pre":
            shared_outs = _compute_shared_experts(
                moe_shards, xs, range(len(moe_shards))
            )
        # Multi-device dispatch (single op).
        all_dispatch_results = batch_mgr.ep_dispatch_all(
            xs,
            all_topk_ids,
            device_ids,
            input_scales=scales,
            layer_idx_per_device=layer_idx_per_device,
        )
        if has_unfused_shared and batch_mgr.config.nvfp4_dyn_global_scales:
            if dyn_shared_side is None:
                shared_outs = [
                    shard.shared_experts(x)
                    for shard, x in zip(moe_shards, xs, strict=True)
                ]
        elif has_unfused_shared:
            shared_outs = _compute_shared_experts(
                moe_shards, xs, range(len(moe_shards))
            )

    # Estimated total token-expert pairs across all devices.
    total_tokens = ops.shape_to_tensor(xs[0].shape)[0]
    for x in xs[1:]:
        total_tokens = total_tokens + ops.shape_to_tensor(x.shape)[0]
    estimated_total_m = (
        total_tokens
        * moe_shards[0].num_experts_per_token
        // batch_mgr.config.n_gpus_per_node
    ).cast(DType.uint32)

    # Per-shard local expert compute. A shard whose FFN epilogue performs
    # the combine send itself returns None: its output went straight to the
    # peers, so there is no local tensor to hand to a combine.
    downs = [
        shard._local_ep_compute(all_dispatch_results[i], x, estimated_total_m)
        for i, (shard, x) in enumerate(zip(moe_shards, xs, strict=True))
    ]
    all_down_projs = [down for down in downs if down is not None]
    ffn_sent = len(all_down_projs) < len(downs)
    if ffn_sent and all_down_projs:
        raise ValueError(
            "the FFN-fused combine send must be all-or-nothing across shards:"
            " a shard that kept its output would have no send to wait on"
        )

    if (
        not batch_mgr.config.use_allreduce
        and not overlap_shared_expert
        and has_unfused_shared
        and batch_mgr.config.nvfp4_dyn_global_scales
        and batch_mgr.config.shared_expert_side_stream == "post"
    ):
        shared_outs = _compute_shared_experts(
            moe_shards, xs, range(len(moe_shards))
        )

    if batch_mgr.config.use_allreduce:
        # launch per-device combine since they don't need to do cross-device
        # communication.
        combine_results: list[TensorValue] = []
        for i, shard in enumerate(moe_shards):
            shard_mgr = shard.ep_batch_manager
            combine_result = shard_mgr.ep_combine(
                all_down_projs[i],
                all_router_weights[i],
                device_ids[i],
                all_topk_ids[i],
            )
            combine_results.append(combine_result)
    elif overlap_shared_expert:
        # Per-device async combine. The shared-expert subgraph was issued
        # earlier between dispatch_async and dispatch_wait; combine_async +
        # combine_wait gives the scheduler a second window to absorb any
        # remaining shared-expert work.
        #
        # When the FFN epilogue already sent, there is nothing to launch here:
        # the payload is in the peer buffers and the arrival signal is
        # published, so the wait below is the only remaining step.
        step_tokens = (
            total_tokens.cast(DType.uint32)
            if batch_mgr.config.combine_mx_min_tokens > 0
            else None
        )
        if not ffn_sent:
            for i, shard in enumerate(moe_shards):
                shard.ep_batch_manager.ep_combine_async(
                    all_down_projs[i], device_ids[i], total_tokens=step_tokens
                )
        combine_results = [
            shard.ep_batch_manager.ep_combine_wait(
                all_router_weights[i], device_ids[i], total_tokens=step_tokens
            )
            for i, shard in enumerate(moe_shards)
        ]
    else:
        if batch_mgr.config.combine_mx_min_tokens > 0:
            raise NotImplementedError(
                "combine_mx_min_tokens is served by the split"
                " ep_combine_async / ep_combine_wait path only"
            )
        # Multi-device combine (single op).
        combine_results = batch_mgr.ep_combine_all(
            all_down_projs, all_router_weights, device_ids
        )

    outputs: list[TensorValue] = []
    for i, x in enumerate(xs):
        out = combine_results[i]
        shared_out = shared_outs[i] if shared_outs is not None else None
        if shared_out is not None:
            out += shared_out
        outputs.append(out.cast(x.dtype))

    return outputs


def forward_moe_sharded_layers(
    shards: Sequence[Callable[[TensorValue], TensorValue]],
    xs: list[TensorValue],
    layer_idx_per_device: list[TensorValue] | None = None,
) -> list[TensorValue]:
    """Forward pass through DP-sharded layers (EP MoE or replicated MLP/MoE).

    For EP-enabled MoE shards this runs the full expert-parallel
    communication path (dispatch -> local compute -> combine).
    For everything else (replicated MLP, non-EP MoE) it falls back to
    :func:`forward_sharded_layers`.

    Args:
        shards: Per-device shard callables (MoE, MLP and so on).
        xs: Input tensors, one per shard.
        layer_idx_per_device: Layer index per device, indexed by device id.

    Returns:
        outputs: Output tensors, one per shard.
    """
    first = shards[0]
    if (
        hasattr(first, "_ep_batch_manager")
        and first._ep_batch_manager is not None
    ):
        return _ep_forward(
            cast(list[MoE], list(shards)),
            xs,
            layer_idx_per_device,
        )
    return forward_sharded_layers(shards, xs)
