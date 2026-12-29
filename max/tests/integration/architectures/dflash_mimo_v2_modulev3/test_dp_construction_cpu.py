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
"""The no-GPU gates of the ModuleV3 MiMo-V2 DFlash pairing's data-parallel
build.

DP attention serves one-device replicas: the batch splits over a mesh whose
single axis is named ``dp``, the routed experts stay expert-parallel over
every device on the P2P backend, and the drafter holds full weights per
replica. What can be checked without an accelerator is checked here: the
signature's DP pair, context lengths and EP tail; the staged DP2xEP2
trace's batch split, dispatch and combine; the drafter's and the KV tree's
full-head placement; the production config build's per-replica checks; the
packed inputs' slots; the EP buffers' verify-row budget; and the refusals.
Mirrors the ModuleV3 base model's own EP/DP construction gates. The
per-row verify's TP2 and DP2xEP2 staging pins its collectives against
the flag-off builds and probes the lengths and live ends the verify rows
are built from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from max import tree
from max.driver import (
    CPU,
    Buffer,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.ep.init import payload_types
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import MHAKVCacheParams, MultiKVCacheParams
from max.pipelines.architectures.mimo_v2_modulev3 import mimo_v2
from max.pipelines.architectures.mimo_v2_modulev3.dflash import DFlashMiMoV2
from max.pipelines.architectures.mimo_v2_modulev3.model_config import (
    MiMoV2Config,
    ep_dispatch_row_budget,
)
from max.pipelines.architectures.mimo_v2_modulev3.quant import (
    MXFP8_DISPATCH_QUANT_CONFIG,
)
from max.pipelines.lib.module_registration import device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _Inputs,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime
from max.pipelines.speculative import SpeculativeConfig, draft_prefix
from max.pipelines.speculative.draft_prefix import replica_frame_mapping
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, Replicated
from mimo_dflash_v3_fixtures import (
    BLOCK,
    DRAFTS,
    _FakeAttrConfig,
    _sm10x_pin,  # noqa: F401
    build_module,
    build_parts,
    fused_weights,
    mask_embedding,
    target_kv_params,
)

N_DEVICES = 2
N_TAIL = 7
"""draft tokens, seed and the five sampling parameters; the bitmask triple
stays off, as the 1-device staging gate keeps it."""
DP_SIGNAL_BUFFER_INDEX = 5
"""Where the engine binds the signal buffers under data parallelism: past
the batch inputs and the batch-split pair the distributed signature
declares among them."""


def _p2p_ep_config(num_devices: int) -> EPConfig:
    """The P2P EP config the pairing builds at DP, tiny-sized.

    DP attention is the P2P dispatch's precondition (each token lives on
    exactly one replica), and the allreduce backend has no whole-batch
    allreduce left to complete its combine under DP.
    """
    return EPConfig(
        dispatch_dtype=DType.float8_e4m3fn,
        dispatch_quant_config=MXFP8_DISPATCH_QUANT_CONFIG,
        combine_dtype=DType.bfloat16,
        hidden_size=4096,
        top_k=8,
        n_experts=16,
        max_tokens_per_rank=512,
        n_gpus_per_node=num_devices,
        n_nodes=1,
        use_allreduce=False,
    )


def _gpu_refs(n_devices: int = N_DEVICES) -> list[DeviceRef]:
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(n_devices)
    return [DeviceRef.GPU(i) for i in range(n_devices)]


@pytest.fixture(scope="module")
def dp_built() -> Any:
    """The fused module built at DP2xEP2, its configs and KV tree, never
    run."""
    refs = _gpu_refs()
    config, draft, kv_tree = build_parts(
        refs,
        data_parallel_degree=N_DEVICES,
        ep_config=_p2p_ep_config(N_DEVICES),
    )
    module = build_module(
        config,
        draft,
        kv_tree,
        structured_output=False,
    )
    return module, config, draft, kv_tree


def test_the_production_config_serves_a_whole_dp_mesh() -> None:
    """The production ``from_huggingface_config`` builds the DP form over
    the whole mesh: its tensor-parallel divisibility checks hold over one
    replica's devices, where the weights shard -- every one-device replica
    holds them unsharded -- where the whole-mesh check a real
    ``--data-parallel-degree 8`` load used to die on ``4 % 8``, and still
    refuses 8 devices without the degree."""
    refs = _gpu_refs(8)
    kv = target_kv_params(refs, num_draft_tokens=BLOCK, data_parallel_degree=8)
    config = MiMoV2Config.from_huggingface_config(
        _FakeAttrConfig(),
        devices=refs,
        kv_params=kv,
        max_seq_len=512,
        data_parallel_degree=8,
    )
    assert config.devices == refs
    with pytest.raises(
        ValueError,
        match="8 devices do not divide the 4 sliding_attention qkv_proj chunks",
    ):
        MiMoV2Config.from_huggingface_config(
            _FakeAttrConfig(),
            devices=refs,
            kv_params=kv,
            max_seq_len=512,
        )


# --------------------------------------------------------------------------- #
# The signature the DP form declares
# --------------------------------------------------------------------------- #


def test_the_dp_signature_declares_the_distributed_group(dp_built: Any) -> None:
    """The DP pair sits inside the batch inputs, the context lengths and
    the EP tail follow the KV tree, and no signal buffers are declared --
    the trace inserts them at the engine's slot past the pair."""
    module, config, draft, kv_tree = dp_built
    call = module.driver_call()
    types = call.input_types
    assert call.driver.input_spec.distributed
    assert call.driver.input_spec.signal_buffer_index == DP_SIGNAL_BUFFER_INDEX
    assert types[0] == TensorType(
        DType.int64, shape=["total_seq_len"], device=DeviceRef.GPU(0)
    )
    assert types[1] == TensorType(
        DType.uint32, shape=["input_row_offsets_len"], device=DeviceRef.GPU(0)
    )
    # The CPU host mirror of the row offsets, beside them.
    assert types[2] == TensorType(
        DType.uint32, shape=["input_row_offsets_len"], device=DeviceRef.CPU()
    )
    assert types[3] == TensorType(
        DType.int64, shape=["return_n_logits"], device=DeviceRef.CPU()
    )
    # Per-replica boundaries: one entry per replica plus the total.
    assert types[4] == TensorType(
        DType.int64, shape=[N_DEVICES + 1], device=DeviceRef.CPU()
    )
    # The tail's EP count is the standard input tree's own, pinned as the base
    # graph's EP gate pins it: the atomic counters plus three pointer
    # tables per buffer group.
    n_ep = len(tree.leaves(payload_types(_p2p_ep_config(N_DEVICES))))
    assert n_ep == 2 * N_DEVICES + 3 * 2
    # The declared count is exactly the batch side, the KV tree, one
    # context length per device, the EP tail and the spec tail -- no
    # signal buffers of its own anywhere.
    n_kv = len(kv_tree.flattened_kv_inputs())
    assert len(types) == 5 + n_kv + N_DEVICES + n_ep + N_TAIL
    # Past the KV tree: one per-device context length, then the EP tail.
    tail_start = len(types) - N_TAIL
    for i in range(tail_start - n_ep - N_DEVICES, tail_start - n_ep):
        assert types[i] == TensorType(
            DType.int32, shape=[1], device=DeviceRef.CPU()
        ), f"slot {i}"
    # The spec-decode tail: draft tokens, then seed and the parameters.
    assert types[tail_start] == TensorType(
        DType.int64,
        shape=["batch_size", "num_steps"],
        device=DeviceRef.GPU(0),
    )
    # The target's degree is the mesh's, and the drafter's matches it.
    assert config.data_parallel_degree == N_DEVICES
    assert draft.data_parallel_degree == N_DEVICES


def test_the_tp_signature_declares_no_distributed_group() -> None:
    """At one replica the signature is exactly the TP export's: no host
    offsets, no batch splits, no context lengths and no EP tail."""
    config, draft, kv_tree = build_parts(_gpu_refs(1))
    module = build_module(config, draft, kv_tree, structured_output=False)
    call = module.driver_call()
    types = call.input_types
    assert not call.driver.input_spec.distributed
    # Each of the three paged leaves ends with its split record.
    assert len(types) == 38
    # The single-device graph declares its own signal buffer at the
    # engine's slot; the batch inputs ahead of it are the TP three.
    assert isinstance(types[3], BufferType)
    assert types[:3] == (
        TensorType(
            DType.int64, shape=["total_seq_len"], device=DeviceRef.GPU(0)
        ),
        TensorType(
            DType.uint32,
            shape=["input_row_offsets_len"],
            device=DeviceRef.GPU(0),
        ),
        TensorType(
            DType.int64, shape=["return_n_logits"], device=DeviceRef.CPU()
        ),
    )


# --------------------------------------------------------------------------- #
# The whole graph at DP2xEP2, staged on virtual B200s
# --------------------------------------------------------------------------- #


def test_the_dp2_graph_stages_with_the_batch_split(dp_built: Any) -> None:
    """The DP2xEP2 graph stages end to end: the trace's signal buffers sit
    past the batch-split pair at the engine's slot, the split carves each
    replica's rows out of the replicated batch, and the MoE keeps its
    global expert dispatch over every device."""
    module, config, draft, _kv_tree = dp_built
    call = module.driver_call()
    staged, _registry = module.stage(
        *call.input_types,
        weights=fused_weights(config, draft),
        signal_buffer_index=call.driver.input_spec.signal_buffer_index,
    )
    inputs = staged.graph.inputs
    # The trace inserts the mesh's signal buffers between the batch-split
    # pair and the KV tree, where the engine's block adapter binds them.
    for i in range(N_DEVICES):
        signal = inputs[DP_SIGNAL_BUFFER_INDEX + i].type
        assert isinstance(signal, BufferType)
        assert signal.dtype == DType.uint8
        assert signal.device == DeviceRef.GPU(i)

    text = str(staged)
    # The split carves each replica's rows from the replicated batch: the
    # slice dims are named after the split, as the base graph's are.
    assert "_input_split_0" in text and "_input_split_1" in text
    # The MoE keeps its global expert dispatch over every device.
    assert text.count("ep.dispatch") >= N_DEVICES
    assert text.count("ep.combine") >= N_DEVICES
    assert text.count("mo.call @mimo_v2_moe") == 3


def test_the_drafter_holds_full_heads_per_replica(dp_built: Any) -> None:
    """At DP2 the drafter keeps every head local -- all its query and KV
    heads per replica, as the target's attention does -- where the TP
    build splits them over the devices."""
    module, _config, _draft, _kv_tree = dp_built
    for layer in module.draft.layers:
        attention = layer.self_attn
        assert attention.data_parallel
        assert attention.local_heads == attention.num_heads
        assert attention.local_key_value_heads == attention.num_key_value_heads


def test_the_kv_tree_holds_every_kv_head_per_replica(dp_built: Any) -> None:
    """Under DP every replica's cache holds the whole KV head set -- the
    axis the TP build shards and the signature comparisons skip on a KV
    block, so a head-sharding regression under DP lands here, not there."""
    _module, _config, _draft, kv_tree = dp_built
    target = kv_tree.children["target"]
    assert isinstance(target, MultiKVCacheParams)
    for name, leaf in target.children.items():
        assert isinstance(leaf, MHAKVCacheParams)
        assert leaf.tensor_parallel_degree == 1, name
        assert leaf.n_kv_heads_per_device == leaf.n_kv_heads, name
    draft = kv_tree.children["draft"]
    assert isinstance(draft, MHAKVCacheParams)
    assert draft.n_kv_heads_per_device == draft.n_kv_heads
    # The TP build over the same devices shards the same heads: the
    # contrast that makes the whole-head assert mean something.
    _c, _d, tp_tree = build_parts([DeviceRef.GPU(i) for i in range(N_DEVICES)])
    tp_target = tp_tree.children["target"]
    assert isinstance(tp_target, MultiKVCacheParams)
    for name, leaf in tp_target.children.items():
        assert isinstance(leaf, MHAKVCacheParams)
        assert leaf.n_kv_heads_per_device == leaf.n_kv_heads // N_DEVICES, name
    tp_draft = tp_tree.children["draft"]
    assert isinstance(tp_draft, MHAKVCacheParams)
    assert tp_draft.n_kv_heads_per_device == tp_draft.n_kv_heads // N_DEVICES


def test_the_dp_module_loads_the_adapted_checkpoint(dp_built: Any) -> None:
    """The fused module's parameters and the adapted ``target.``/``draft.``
    checkpoint stay equal as sets: DP replicates weights rather than
    renaming them, but the strict load still has to pin the contract."""
    module, config, draft, _kv_tree = dp_built
    names = {name for name, _ in module.parameters}
    weights = fused_weights(config, draft)
    assert names == set(weights), (
        f"module lacks {sorted(set(weights) - names)[:8]}; no parameter "
        f"matches {sorted(names - set(weights))[:8]}"
    )


def test_the_packed_inputs_fill_the_dp_slots(dp_built: Any) -> None:
    """The pairing's packed inputs mirror the DP signature slot for slot:
    the host offsets and the splits among the batch inputs, the signal
    buffers inserted at the engine's slot past them, then the KV tree, the
    context lengths and the EP tail."""
    module, _config, _draft, _kv_tree = dp_built
    spec = module.driver_call().driver.input_spec

    def buffer() -> Buffer:
        return Buffer.zeros([1], DType.int64, device=CPU())

    inputs = _Inputs(
        tokens=buffer(),
        input_row_offsets=buffer(),
        return_n_logits=buffer(),
        signal_buffers=[buffer() for _ in range(N_DEVICES)],
        host_input_row_offsets=buffer(),
        data_parallel_splits=buffer(),
        batch_context_lengths=[buffer() for _ in range(N_DEVICES)],
        ep_inputs=(buffer(),),
        draft_tokens=buffer(),
        seed=buffer(),
        temperature=buffer(),
        top_k=buffer(),
        max_k=buffer(),
        top_p=buffer(),
        min_top_p=buffer(),
        spec=spec,
    )
    buffers = inputs.buffers
    assert buffers[:5] == (
        inputs.tokens,
        inputs.input_row_offsets,
        inputs.host_input_row_offsets,
        inputs.return_n_logits,
        inputs.data_parallel_splits,
    )
    end = DP_SIGNAL_BUFFER_INDEX + N_DEVICES
    assert buffers[DP_SIGNAL_BUFFER_INDEX:end] == tuple(inputs.signal_buffers)
    assert buffers[end : end + N_DEVICES] == tuple(inputs.batch_context_lengths)
    assert buffers[end + N_DEVICES] is inputs.ep_inputs[0]
    assert buffers[end + N_DEVICES + 1] is inputs.draft_tokens


# --------------------------------------------------------------------------- #
# The per-row verify's multi-device staging
# --------------------------------------------------------------------------- #


def _per_row() -> SpeculativeConfig:
    """The per-row config the ``max export`` on arm serves."""
    return SpeculativeConfig(
        speculative_method="dflash",
        num_speculative_tokens=DRAFTS,
        per_row_verify=True,
    )


def _staged_text(
    n_devices: int,
    *,
    data_parallel_degree: int = 1,
    speculative: SpeculativeConfig | None = None,
    artifact_export: bool = False,
) -> tuple[str, Any]:
    """The fused module staged on virtual SM100 devices, and its module.

    The trace never runs, so it needs no GPU; the module's SM100 pin
    makes the kernel wrappers trace the shape paths the B200 box will
    compile. The per-row config builds its own driver, so the two arms
    stage their own graphs.
    """
    refs = _gpu_refs(n_devices)
    kwargs: dict[str, Any] = {"data_parallel_degree": data_parallel_degree}
    if data_parallel_degree > 1:
        kwargs["ep_config"] = _p2p_ep_config(n_devices)
    config, draft, kv_tree = build_parts(refs, **kwargs)
    module = build_module(
        config,
        draft,
        kv_tree,
        structured_output=False,
        speculative=speculative,
        artifact_export=artifact_export,
    )
    call = module.driver_call()
    staged, _registry = module.stage(
        *call.input_types,
        weights=fused_weights(config, draft),
        signal_buffer_index=call.driver.input_spec.signal_buffer_index,
    )
    return str(staged), module


def test_an_exports_replicas_draft_into_their_own_pools() -> None:
    """A data-parallel export's sampled draft leaves each replica's proposals
    in the pool on its device, where the replica's verdict reads them."""
    text, _module = _staged_text(
        N_DEVICES,
        data_parallel_degree=N_DEVICES,
        speculative=SpeculativeConfig(
            speculative_method="dflash",
            num_speculative_tokens=DRAFTS,
            draft_proposal="sampled",
        ),
        artifact_export=True,
    )
    assert text.count("sampler.fused_token_sampling_into_pool") == N_DEVICES
    assert text.count("sampler.accept_pair_rows") == N_DEVICES
    assert "sampler.fused_token_sampling_with_dist" not in text


def _collective_counts(text: str) -> tuple[int, int]:
    """The trace's broadcast and allgather counts."""
    return (
        text.count("mo.distributed.broadcast"),
        text.count("mo.distributed.allgather"),
    )


@dataclass
class _RowsProbe:
    """What the real verify-rows builder got and built in a staged trace."""

    live_ends: Tensor | None = None
    placed_live_ends: Tensor | None = None
    frames: Tensor | None = None


def _record_rows(probe: _RowsProbe) -> Callable[..., Tensor]:
    """Wraps the real builder, recording its live ends and the rows it builds."""
    real = mimo_v2.verify_rows

    real_place = draft_prefix.place_on_mesh

    def place(tensor: Tensor, mesh: DeviceMesh) -> Tensor:
        placed = real_place(tensor, mesh)
        if tensor is probe.live_ends:
            probe.placed_live_ends = placed
        return placed

    def record(*args: Any, **kwargs: Any) -> Tensor:
        probe.live_ends = kwargs.get("live_ends")
        with patch.object(draft_prefix, "place_on_mesh", place):
            probe.frames = real(*args, **kwargs)
        return probe.frames

    return record


def test_the_tp2_per_row_staging_keeps_the_replica_join_out() -> None:
    """At TP2 the per-row verify stages with the per-row placements the
    flag-off build never makes, and no replica join: one replica holds
    the whole batch, so the rows builder reads the global ends
    unchanged."""
    off_text, _off_module = _staged_text(N_DEVICES)
    off_broadcast, off_allgather = _collective_counts(off_text)
    assert off_broadcast > 0, "the flag-off build broadcasts its batch"

    probe = _RowsProbe()
    with patch.object(mimo_v2, "verify_rows", _record_rows(probe)):
        on_text, on_module = _staged_text(N_DEVICES, speculative=_per_row())
    driver = on_module.driver_call().driver
    assert driver.input_spec.include_per_row_verify
    # One replica: the builder places the global ends on every device, as
    # the prefix gather's probe saw them.
    placed = probe.placed_live_ends
    assert placed is not None
    assert all(
        isinstance(placement, Replicated)
        for placement in placed.mapping.placements
    )
    on_broadcast, on_allgather = _collective_counts(on_text)
    # Per-row adds three broadcasts the flag-off tail never makes: the verify
    # lengths, the live ends and the width's range, as on main.
    assert on_broadcast == off_broadcast + 3
    # One replica: no join exists for the gather to replace or duplicate.
    assert on_allgather == off_allgather


def test_the_dp2_per_row_staging_gathers_each_replicas_own_ends() -> None:
    """At DP2xEP2 each replica gathers its own rows' prefixes and keeps
    them: no allgather joins them, and the rows builder gets the replica
    splits and degree it rebases the live ends with. The rebase's values
    are pinned on the CPU mesh by test_verify_per_row's DP case."""
    off_text, _off_module = _staged_text(
        N_DEVICES, data_parallel_degree=N_DEVICES
    )
    off_broadcast, off_allgather = _collective_counts(off_text)

    probe = _RowsProbe()
    with patch.object(mimo_v2, "verify_rows", _record_rows(probe)):
        on_text, on_module = _staged_text(
            N_DEVICES,
            data_parallel_degree=N_DEVICES,
            speculative=_per_row(),
        )
    driver = on_module.driver_call().driver
    assert driver.input_spec.include_per_row_verify
    # Each replica builds its own rows in its local frame: one shard per
    # device, laid out as the shared frame mapping says.
    frames = probe.frames
    assert frames is not None
    assert len(frames.local_shards) == N_DEVICES
    assert frames.mapping == replica_frame_mapping(
        frames.mapping.mesh, N_DEVICES
    )
    on_broadcast, on_allgather = _collective_counts(on_text)
    # Per-row adds three broadcasts the flag-off tail never makes: the verify
    # lengths, the live ends and the width's range, as on main.
    assert on_broadcast == off_broadcast + 3
    # Neither build joins the replicas' verify rows. The per-row head's one
    # more allgather brings the drafts' scores to device 0 beside them.
    assert on_allgather == off_allgather + 1


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def test_dp_without_ep_is_refused() -> None:
    """DP attention without an EP config is a wiring error, not a
    silent tensor-parallel build -- the base target's own rule, reached
    through the spec target."""
    config, draft, kv_tree = build_parts(
        _gpu_refs(), data_parallel_degree=N_DEVICES
    )
    with pytest.raises(ValueError, match="no EP config"):
        build_module(config, draft, kv_tree, structured_output=False)


def test_a_dp_tp_mesh_is_refused() -> None:
    """A dp x tp mesh -- 2 replicas over 4 devices -- fits no one-device
    replica per device: the target's own guard refuses the module build,
    the same rule the target's build refuses the load with."""
    config, draft, kv_tree = build_parts(
        _gpu_refs(4), data_parallel_degree=2, ep_config=_p2p_ep_config(4)
    )
    with pytest.raises(NotImplementedError, match="must equal the device"):
        build_module(config, draft, kv_tree, structured_output=False)


def test_a_degree_above_the_device_count_is_refused() -> None:
    """A drafter degree with no device to hold each replica is refused by
    the drafter's own guard; the target's covers the rest of the mesh."""
    _config, draft, _kv_tree = build_parts(
        _gpu_refs(),
        data_parallel_degree=N_DEVICES,
        ep_config=_p2p_ep_config(N_DEVICES),
    )
    mismatched = replace(draft, data_parallel_degree=N_DEVICES + 1)
    with pytest.raises(NotImplementedError, match="must equal the device"):
        DFlashMiMoV2(mismatched, mask_embedding=mask_embedding())


# --------------------------------------------------------------------------- #
# The EP dispatch buffers' verify-row budget
# --------------------------------------------------------------------------- #


def _pipeline_config(
    max_batch_size: int | None, *, speculative: bool = True
) -> Any:
    """A pipeline-config stand-in carrying the knobs the row budget reads."""
    return SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=N_DEVICES),
        runtime=SimpleNamespace(
            ep_size=N_DEVICES,
            ep_use_allreduce=False,
            enable_chunked_prefill=True,
            max_batch_input_tokens=256,
            max_batch_size=max_batch_size,
        ),
        speculative=(
            SimpleNamespace(draft_width=DRAFTS) if speculative else None
        ),
        artifact_export=False,
    )


def _ep_config_of(pipeline_config: Any, config: MiMoV2Config) -> EPConfig:
    """The registered config's EP config, as ``initialize`` completes it.

    The row budget the pipeline config carries lands on the config the
    way ``MiMoV2Config.initialize`` sets it, and the runtime mirrors the
    one the registered builder builds for the same deployment.
    """
    config = replace(
        config,
        ep_row_budget=(
            ep_dispatch_row_budget(pipeline_config)
            if pipeline_config.runtime.ep_size > 1
            else 0
        ),
        chunked_prefill=pipeline_config.runtime.enable_chunked_prefill,
    )
    runtime = ModuleRuntime(
        mesh=device_mesh(
            [ref.to_device() for ref in config.devices],
            pipeline_config.model.data_parallel_degree,
        ),
        data_parallel_degree=pipeline_config.model.data_parallel_degree,
        max_batch_input_tokens=pipeline_config.runtime.max_batch_input_tokens,
        max_batch_total_tokens=None,
        ep_size=pipeline_config.runtime.ep_size,
        ep_use_allreduce=pipeline_config.runtime.ep_use_allreduce,
    )
    return config.expert_parallel_config(runtime)


def test_the_ep_config_counts_the_verify_rows() -> None:
    """A speculative build's dispatch buffers hold a full decode step's
    merged verify rows -- the scheduler's active-token budget plus every
    request's drafts -- where the base target's hold the budget alone,
    and nothing else about the config differs."""
    config, _draft, _kv_tree = build_parts(
        _gpu_refs(), data_parallel_degree=N_DEVICES
    )
    speculating = _pipeline_config(max_batch_size=32)
    base = _pipeline_config(max_batch_size=32, speculative=False)
    built = _ep_config_of(speculating, config)
    # 256 active rows + 32 requests x 7 draft rows; the P2P divide is a
    # no-op at DP, where tp_size is 1.
    assert built == replace(
        _ep_config_of(base, config),
        max_tokens_per_rank=256 + 32 * DRAFTS,
    )
    assert ep_dispatch_row_budget(speculating) == 256 + 32 * DRAFTS
    assert ep_dispatch_row_budget(base) == 256


def test_the_ep_config_refuses_an_unbounded_verify_batch() -> None:
    """Without ``max_batch_size`` nothing bounds the requests a verify
    step carries, so the draft rows are unbounded too -- refused at
    build, not overrun at runtime."""
    config, _draft, _kv_tree = build_parts(
        _gpu_refs(), data_parallel_degree=N_DEVICES
    )
    with pytest.raises(ValueError, match="needs max_batch_size"):
        _ep_config_of(_pipeline_config(max_batch_size=None), config)


@pytest.mark.parametrize("per_row", [False, True], ids=["sampled", "per_row"])
def test_each_replica_receives_its_own_logits(per_row: bool) -> None:
    """At DP2xEP2 each replica verifies and drafts its own rows on its own
    device: the head split over every device hands each replica only its
    own rows of the verify's and the draft head's logits, in one
    all-to-all each. Sampled drafts keep their distributions per replica; a
    per-row verify gathers each replica's own row prefixes."""
    text, module = _staged_text(
        N_DEVICES,
        data_parallel_degree=N_DEVICES,
        speculative=SpeculativeConfig(
            speculative_method="dflash",
            num_speculative_tokens=DRAFTS,
            draft_proposal="argmax" if per_row else "sampled",
            per_row_verify=per_row,
        ),
    )
    assert text.count("mo.distributed.all_to_all") == 2
    driver = module.driver_call().driver
    assert driver.input_spec.draft_probs_replicas == (
        0 if per_row else N_DEVICES
    )
