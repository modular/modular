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
"""How spec decoding calls each target architecture's module.

The modules MAX architectures build share no calling convention: each takes its
inputs in an order of its own and returns its outputs by position. A driver
can't call a target without knowing which architecture built it, so each
target's package holds a target adapter, its ``spec_adapters`` module, that
holds its call. ``_TARGET_ADAPTERS`` names the module of each target
architecture's :class:`TargetAdapter`, which takes what it leaves out from
Llama 3's and holds a target's differences under one speculative method in
``by_method``. A target whose ModuleV3 variant builds a module of another
kind names that variant's adapter under the variant's own name.

A package outside MAX registers its target's module with
:func:`register_target_adapter` when it registers its architectures.

A module is imported only when one of its targets runs, so spec decoding
imports no architecture it doesn't run, and a build that doesn't ship a private
target's package never imports it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from max import tree
from max.driver import Buffer, Device
from max.graph import BufferType, TensorType, Value
from max.nn.legacy.layer import Module
from max.nn.outputs import TapSpec
from max.pipelines.context import TextContext

from ..block_driver import BlockBatch, BlockProposer
from ..block_driver import SpecWatermark as _SpecWatermark
from ..config import SpeculativeConfig
from ..driver import SequentialBatch, SequentialProposer
from ..spec_target import Verified
from .target_adapter import (
    STAGE_BOUNDARY,
    LazyByMethod,
    SpecGraphTrace,
    TargetAdapter,
    TracedSpecGraph,
)

HISPARSE_INPUTS = "hisparse_inputs"
"""The key of a driver batch's ``extra`` that holds the target's HiSparse
graph inputs: the host and hot tables per device, then the host mirror, in
the order the signature declares them.

Only a target whose graph declares them reads the key; the draft never
does, because its latent and indexer stay fully resident."""

__all__ = [
    "HISPARSE_INPUTS",
    "STAGE_BOUNDARY",
    "LazyByMethod",
    "SpecGraphTrace",
    "TracedSpecGraph",
    "VerifyFn",
    "batch_distributed_buffers",
    "batch_replay_buffers",
    "batch_trailing_buffers",
    "block_proposer",
    "check",
    "draft_score_source_route_error",
    "ep_input_tree",
    "ep_input_types",
    "ep_tail",
    "extra",
    "fold_index_glue",
    "graph_trace",
    "has_adapter",
    "hisparse_input_types",
    "host_token_domain",
    "merged_rows_marker",
    "per_row_verify_layout_error",
    "per_row_verify_route_error",
    "prepares_every_batch",
    "primary_kv",
    "register_target_adapter",
    "relaxed_thinking_acceptance",
    "replay_enabled",
    "replay_extra",
    "replay_input_types",
    "sequential_proposer",
    "served_spec_methods",
    "signal_buffer_index",
    "speculates_on_last_stage",
    "successor_replay",
    "trailing_buffers",
    "trailing_input_tree",
    "trailing_input_types",
    "verifies_per_row",
    "verify_commits_long_rows",
    "verify_for",
    "verify_takes_prefill_rows",
    "watermark",
    "wires_head_score",
]


VerifyFn = Callable[[SequentialBatch | BlockBatch], Verified[Any]]
"""Verifies a driver batch on the target."""

_TARGET_ADAPTERS: Mapping[str, str] = {
    "BeamForCausalLM_ModuleV3": ".beam_modulev3.spec_adapters",
    "DeepseekV3ForCausalLM": ".deepseekV3_common.spec_adapters",
    "DeepseekV4ForCausalLM": ".deepseekV4.spec_adapters",
    # DFly2's adapter module holds the call, since it depends on the
    # DSpark trunk's.
    "DeepseekV41ForCausalLM": ".deepseekV41.dfly_spec_adapters",
    "Gemma4ForConditionalGeneration": ".gemma4.spec_adapters",
    "Gemma4ForConditionalGeneration_ModuleV3": ".gemma4_modulev3.spec_adapters",
    "Gemma4UnifiedForConditionalGeneration": ".gemma4.spec_adapters",
    "Gemma4UnifiedForConditionalGeneration_ModuleV3": (
        ".gemma4_modulev3.spec_adapters"
    ),
    "Glm5NextForConditionalGeneration_ModuleV3": ".glm5_next.spec_adapters",
    "GlmMoeDsaForCausalLM": ".glm5_1_modulev3.spec_adapters",
    "GraniteForCausalLM_ModuleV3": ".llama3_modulev3.spec_adapters",
    "HYV4ForCausalLM": ".hy_v4.spec_adapters",
    "HYV4ForCausalLM_ModuleV3": ".hy_v4.spec_adapters",
    "HYV4VLForConditionalGeneration_ModuleV3": ".hy_v4.vl_spec_adapters",
    # DFly is Hy4-flash's one method, and the adapter lives in the target's
    # package, beside the drafter whose graph it builds.
    "HYV4FlashForConditionalGeneration_ModuleV3": (
        ".hy_v4_flash.dfly_spec_adapters"
    ),
    "Inkling2ForConditionalGeneration_ModuleV3": ".inkling2.spec_adapters",
    "InklingForConditionalGeneration": ".inkling.spec_adapters",
    "KimiK25ForConditionalGeneration": ".kimik2_5.spec_adapters",
    "KimiK3ForConditionalGeneration_ModuleV3": (
        ".kimi_k3_modulev3.dspark.spec_adapters"
    ),
    # K3.1 is K3 post-trained: the same tower, the same drafter and the same
    # fused graph, with the full-attention layers gated DSA. Its adapter is
    # K3's with batch preparation on and no mixed-verify records: its fused
    # verify refuses a prompt row, so it records none.
    "KimiK31ForConditionalGeneration_ModuleV3": (
        ".kimi_k3_modulev3.dspark.k31_spec_adapters"
    ),
    "LagunaForCausalLM_ModuleV3": ".laguna_modulev3.spec_adapters",
    "LlamaForCausalLM": ".llama3.spec_adapters",
    "LlamaForCausalLM_ModuleV3": ".llama3_modulev3.spec_adapters",
    "MiMoV2ForCausalLM": ".mimo_v2_modulev3.spec_adapters",
    "MistralLarge4ForConditionalGeneration_ModuleV3": (
        ".mistral_large4_modulev3.spec_adapters"
    ),
    "MuseSparkForConditionalGeneration_ModuleV3": ".muse_spark.spec_adapters",
    "NemotronHForCausalLM": ".nemotron_h_modulev3.spec_adapters",
    "NemotronHForCausalLM_ModuleV3": ".nemotron_h_modulev3.spec_adapters",
    "Qwen3_5ForCausalLM": ".qwen3_5.spec_adapters",
    "Qwen3_5ForCausalLM_ModuleV3": ".qwen3_5_modulev3.spec_adapters",
    "Qwen3_5ForConditionalGeneration": ".qwen3_5.spec_adapters",
    "Qwen3_5ForConditionalGeneration_ModuleV3": (
        ".qwen3_5_modulev3.spec_adapters"
    ),
    "Qwen4ExpForConditionalGeneration": "qwen4_exp_spec",
}


_REGISTERED_ADAPTERS: dict[str, str] = {}
"""The adapter modules that packages outside MAX register, by target name."""


def register_target_adapter(name: str, module: str) -> None:
    """Names the module that holds a custom target's :class:`TargetAdapter`.

    Spec decoding then finds the target's call under ``name``, which is an
    architecture's name or a registered decoder's class name. A registration
    for an architecture MAX also adapts takes its place, so a package that
    extends a built-in target, such as with a text watermark, serves it with
    its own adapter.

    Args:
        name: The target's name.
        module: The importable module that defines ``ADAPTER``.
    """
    _REGISTERED_ADAPTERS[name] = module


def _adapter_module(target_arch: str) -> str | None:
    """Returns the module of the target's adapter, or ``None``."""
    if target_arch in _REGISTERED_ADAPTERS:
        return _REGISTERED_ADAPTERS[target_arch]
    return _TARGET_ADAPTERS.get(target_arch)


def _target_adapter(target_arch: str) -> TargetAdapter:
    # A ModuleV3 variant without an adapter of its own is its target's only
    # variant, and takes the adapter named for the target.
    if _adapter_module(target_arch) is None:
        target_arch = target_arch.removesuffix("_ModuleV3")
    module = _adapter_module(target_arch)
    if module is None:
        raise ValueError(
            f"Spec decoding has no call for a {target_arch} target."
        )
    adapter = importlib.import_module(
        module, "max.pipelines.architectures"
    ).ADAPTER
    assert isinstance(adapter, TargetAdapter)
    return adapter


def has_adapter(target_arch: str) -> bool:
    """Returns whether spec decoding holds a call under exactly this name.

    A ModuleV3 variant counts only when it names an adapter of its own.
    """
    return _adapter_module(target_arch) is not None


def served_spec_methods(target_arch: str) -> frozenset[str]:
    """Returns the speculative methods this target serves.

    Read by a target's own config when it sizes caches or refuses a
    method, so the answer comes from the adapter the registry holds.
    """
    adapter = _adapter_if_any(target_arch)
    return adapter.served_spec_methods if adapter is not None else frozenset()


def _adapter_if_any(
    target_arch: str, method: str | None = None
) -> TargetAdapter | None:
    """Returns the method's adapter, or ``None`` if neither name has one."""
    if has_adapter(target_arch) or has_adapter(
        target_arch.removesuffix("_ModuleV3")
    ):
        return _adapter(target_arch, method)
    return None


def _adapter(target_arch: str, method: str | None = None) -> TargetAdapter:
    """Returns the target's adapter, or its adapter under ``method``."""
    adapter = _target_adapter(target_arch)
    return adapter.by_method.get(method, adapter) if method else adapter


def verify_for(
    target_arch: str,
    target: Module,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
    method: str,
) -> VerifyFn:
    """Returns how a built target module verifies under a spec-decode driver.

    Args:
        target_arch: The target checkpoint's architecture name.
        target: The module the target's pipeline model built.
        target_config: The config it was built from.
        tap: The hidden-state tap the target was built to return.
        draft_config: The config the draft was built from.
        method: The speculative method the driver builds, which selects
            the target's per-method adapter when it has one (the dfly
            verify, say, over the trunk's DSpark form).
    """
    return _adapter(target_arch, method).verify(
        target, target_config, tap, draft_config
    )


def primary_kv(target_arch: str, method: str) -> str:
    """Returns the name of the KV leaf a driver dispatches the target over.

    The target's other leaves ride in the driver batch's ``passthrough_kv``,
    under their names in the KV tree. A target with one leaf has the name
    ``""``.
    """
    return _adapter(target_arch, method).primary_kv


def ep_input_tree(target_arch: str, target: Module) -> object | None:
    """Returns the group that names a target's expert-parallel inputs.

    It is ``None`` when no group names them.
    """
    return _adapter(target_arch).ep_input_tree(target)


def ep_input_types(
    target_arch: str, target: Module
) -> Sequence[TensorType | BufferType]:
    """Returns the expert-parallel inputs of a built target module.

    They are the leaves of :func:`ep_input_tree` when a group names them.
    """
    named = ep_input_tree(target_arch, target)
    if named is not None:
        return tree.leaves(named)
    return _adapter(target_arch).ep_input_types(target)


def ep_tail(target_arch: str, target: Module) -> bool:
    """Returns whether the target declares them on an undistributed signature."""
    return _adapter(target_arch).ep_tail(target)


def hisparse_input_types(
    target_arch: str, method: str, target_config: Any
) -> Sequence[TensorType | BufferType]:
    """Returns the target's HiSparse inputs, which follow the EP inputs.

    Empty when the target keeps every latent page resident.
    """
    return _adapter(target_arch, method).hisparse_input_types(target_config)


def batch_distributed_buffers(
    target_arch: str, target_inputs: object
) -> tuple[Sequence[Buffer] | None, Sequence[Buffer]]:
    """Returns the per-device context lengths and the prepared buffers.

    The buffers are the ones in :func:`ep_input_types` that the target's batch
    processor prepared.

    ``None`` context lengths when it prepares none.
    """
    return _adapter(target_arch).batch_distributed_buffers(target_inputs)


def speculates_on_last_stage(target_arch: str, method: str) -> bool:
    """Returns whether ``method`` builds as the last pipeline stage.

    The answer covers the target's fused graph.
    """
    return _adapter(target_arch, method).speculates_on_last_stage


def check(
    target_arch: str, speculative: SpeculativeConfig, structured_output: bool
) -> None:
    """Raises if the target can't verify under the speculative config."""
    _adapter(target_arch, speculative.speculative_method).check(
        speculative, structured_output
    )


def relaxed_thinking_acceptance(target_arch: str) -> bool:
    """Returns whether a reasoning model's drafts may be accepted.

    The relaxed in-thinking rule decides it.
    """
    return _adapter(target_arch).relaxed_thinking_acceptance


def fold_index_glue(target_arch: str) -> bool:
    """Returns whether the target's accept path folds its index glue.

    A target opts into the folded single-launch ops; the default keeps the
    whole-tensor op chains.
    """
    return _adapter(target_arch).fold_index_glue


def host_token_domain(target_arch: str) -> bool:
    """Returns whether the target's fused graph takes its tokens on the host.

    Its drafts and sampling parameters go with them.
    """
    return _adapter(target_arch).host_token_domain


def graph_trace(
    target_arch: str, pipeline_config: Any, max_batch_size: int
) -> SpecGraphTrace | None:
    """Returns how the target traces the fused ModuleV3 graph itself.

    ``None`` for a target whose graph traces once over symbolic dims.
    """
    return _adapter(target_arch).graph_trace(pipeline_config, max_batch_size)


def prepares_every_batch(target_arch: str) -> bool:
    """Returns whether the target prepares every batch of a pairing.

    The inputs past the canonical tail count.
    """
    return _adapter(target_arch).prepares_every_batch


def verify_commits_long_rows(target_arch: str, method: str) -> bool:
    """Returns whether the target's verify commits a long row.

    A long row is longer than one token and its drafts, and the commit must
    happen in every recurrent leaf under ``method``. The export records the
    answer.
    """
    return _adapter(target_arch, method).verify_commits_long_rows


def verify_takes_prefill_rows(
    target_arch: str, method: str, target_config: Any
) -> bool:
    """Returns whether the verify commits a prefill row in a verify step.

    An engine may then mix a prompt row into the step, as Mach's artifact
    boot decides from the export's record.
    """
    return _adapter(target_arch, method).verify_takes_prefill_rows(
        target_config
    )


def successor_replay(target_arch: str, method: str) -> bool:
    """Returns whether the draft head reads each position's successor.

    An engine then replays a cached prompt row's boundary token, as Mach's
    artifact boot decides from the export's record.
    """
    return _adapter(target_arch, method).successor_replay


def verifies_per_row(
    target_arch: str,
    method: str,
    *,
    data_parallel_degree: int = 1,
    hisparse: bool = False,
    decode_context_parallel_degree: int = 1,
    n_devices: int = 1,
) -> bool:
    """Returns whether ``method``'s verify wires per-row prefix selection.

    The layout arguments are the export's; an adapter that declares no
    layout rule serves every layout its method does. A target with no
    spec adapter wires none. The answer comes from the method's own
    adapter, not the trunk's.
    """
    adapter = _adapter_if_any(target_arch, method)
    return (
        adapter is not None
        and method in adapter.per_row_verify_methods
        and per_row_verify_layout_error(
            target_arch,
            method,
            data_parallel_degree=data_parallel_degree,
            hisparse=hisparse,
            decode_context_parallel_degree=decode_context_parallel_degree,
            n_devices=n_devices,
        )
        is None
    )


def merged_rows_marker(target_arch: str, method: str) -> bool:
    """Whether the per-row verify pins the merged extent via ``merged_rows``.

    The block driver's per-row width read host-reads ``merged_seq_len``;
    a signature that leaves the dim unpinned closes a dependency cycle at
    compile, because the prefix merge consumes the packed count a shape
    read computes from the merge's own output extent. This is the DSV4.1
    ``image_token_mask`` pattern extended to a route that does not
    already carry a pin, so a target that does, as DSV4.1's own strictly
    validated engine contract records, must not opt in.

    Args:
        target_arch: The target checkpoint's architecture name.
        method: The speculative method the pairing runs.

    Returns:
        Whether the driver declares the marker under ``method``.
    """
    adapter = _adapter_if_any(target_arch)
    return adapter is not None and method in adapter.merged_rows_marker_methods


def watermark(target_arch: str, method: str) -> _SpecWatermark | None:
    """Returns the text watermark the target's block draft carries.

    Args:
        target_arch: The target checkpoint's architecture name.
        method: The speculative method the pairing runs.

    Returns:
        The watermark a ``speculative.watermark`` export builds under
        ``method``, or ``None`` when the target provides none.
    """
    adapter = _adapter_if_any(target_arch, method)
    return None if adapter is None else adapter.watermark


def per_row_verify_layout_error(
    target_arch: str,
    method: str,
    *,
    data_parallel_degree: int,
    hisparse: bool,
    decode_context_parallel_degree: int,
    n_devices: int,
) -> str | None:
    """Returns why the target cannot serve per-row verify on this layout.

    An adapter with no layout rule serves every layout, so only an
    adapter that checked layouts apart refuses any. The answer comes
    from the method's own adapter, not the trunk's.
    """
    adapter = _adapter_if_any(target_arch, method)
    if adapter is None or adapter.per_row_verify_layout_error is None:
        return None
    return adapter.per_row_verify_layout_error(
        data_parallel_degree,
        hisparse,
        decode_context_parallel_degree,
        n_devices,
    )


def per_row_verify_route_error(
    *,
    wired_per_row: bool,
    per_row_verify: bool,
    layout_error: str | None = None,
) -> str | None:
    """Returns why the route cannot serve a per-row verify, else ``None``.

    Args:
        wired_per_row: Whether the resolved route's verify path wires
            per-row prefix selection, as :func:`verifies_per_row` reports.
        per_row_verify: Whether the export asks for per-row verify.
        layout_error: Why the export's layout cannot serve it, as
            :func:`per_row_verify_layout_error` reports.
    """
    if per_row_verify and layout_error is not None:
        return (
            f"--per-row-verify is not exported for this layout: {layout_error}"
        )
    if per_row_verify and not wired_per_row:
        return (
            "--per-row-verify is not exported for this route: no verify "
            "path of this export wires per-row prefix selection into its "
            "graph"
        )
    return None


def wires_head_score(target_arch: str, method: str) -> bool:
    """Returns whether ``method``'s drafter wires a checkpoint confidence head.

    A target with no spec adapter wires none. This is a route capability,
    not a model name: the ``head`` score source is exported only where the
    drafter mounts the head. The answer comes from the method's own
    adapter, not the trunk's.
    """
    adapter = _adapter_if_any(target_arch, method)
    return adapter is not None and method in adapter.head_score_methods


def draft_score_source_route_error(
    *, wired_head: bool, score_source: str | None
) -> str | None:
    """Returns why the route cannot serve a score source, else ``None``.

    Args:
        wired_head: Whether the resolved route's drafter wires a
            checkpoint confidence head into its graph, as
            :func:`wires_head_score` reports.
        score_source: The export's requested ``--draft-score-source``.
    """
    if score_source == "head" and not wired_head:
        return (
            "--draft-score-source head is not exported for this route: "
            "no drafter of this export wires a checkpoint confidence head "
            "into its graph"
        )
    return None


def signal_buffer_index(target_arch: str) -> int | None:
    """Returns where a fused graph takes its signal buffers.

    The result is fixed across device counts, or none when the graph does not
    fix it.
    """
    return _adapter(target_arch).signal_buffer_index


def takes_vision_inputs(
    target_arch: str, method: str, target_config: Any
) -> bool:
    """Returns whether this deployment takes cached vision inputs."""
    return _adapter(target_arch, method).takes_vision_inputs(target_config)


def trailing_input_types(
    target_arch: str, method: str, target_config: Any
) -> Sequence[TensorType | BufferType]:
    """Returns the inputs the target's call takes past the canonical tail."""
    return _adapter(target_arch, method).trailing_input_types(target_config)


def trailing_input_tree(
    target_arch: str, method: str, target_config: Any
) -> Mapping[str, object] | None:
    """Returns the groups that name :func:`trailing_input_types`.

    ``None`` for a target whose trailing inputs an exported graph leaves
    unnamed.
    """
    return _adapter(target_arch, method).trailing_input_tree(target_config)


def trailing_buffers(
    target_arch: str,
    method: str,
    target_config: Any,
    contexts: Sequence[TextContext],
    devices: Sequence[Device],
) -> list[Buffer]:
    """Returns the trailing inputs that no KV child holds.

    They are a batch's values of :func:`trailing_input_types`.

    Args:
        target_arch: The target checkpoint's architecture name.
        method: The speculative method.
        target_config: The config the target was built from.
        contexts: The batch, in the order its tokens are merged in.
        devices: The devices the target runs on.
    """
    return _adapter(target_arch, method).trailing_buffers(
        target_config, contexts, devices
    )


def batch_trailing_buffers(
    target_arch: str, method: str, target_inputs: object
) -> list[Buffer]:
    """Returns the trailing inputs that the target prepared.

    They are the batch's values of :func:`trailing_input_types`, for a target
    whose batch processor prepares the pairing's batches.
    """
    return _adapter(target_arch, method).batch_trailing_buffers(target_inputs)


def extra(
    target_arch: str,
    method: str,
    target_config: Any,
    trailing: Sequence[Value[Any]],
) -> dict[str, Any]:
    """Returns what the target's call reads of the trailing graph inputs.

    The driver hands it to the verify and the proposer as the batch's
    ``extra``.
    """
    return _adapter(target_arch, method).extra(target_config, trailing)


def replay_enabled(
    target_arch: str, method: str, pipeline_config: Any, target_config: Any
) -> bool:
    """Returns whether the pairing compiles a replay graph beside the full one."""
    return _adapter(target_arch, method).replay_enabled(
        pipeline_config, target_config
    )


def replay_input_types(
    target_arch: str, method: str, target_config: Any
) -> Sequence[TensorType | BufferType]:
    """Returns the inputs only the replay graph takes, last of all."""
    return _adapter(target_arch, method).replay_input_types(target_config)


def batch_replay_buffers(
    target_arch: str, method: str, target_inputs: object
) -> list[Buffer]:
    """Returns the replay inputs that the target prepared.

    They are the batch's values of :func:`replay_input_types`, and empty for the
    full graph.
    """
    return _adapter(target_arch, method).batch_replay_buffers(target_inputs)


def replay_extra(
    target_arch: str,
    method: str,
    target_config: Any,
    replay: Sequence[Value[Any]],
) -> dict[str, Any]:
    """Returns what the target's call reads of the replay graph's inputs."""
    return _adapter(target_arch, method).replay_extra(target_config, replay)


def block_proposer(
    target_arch: str,
    verify: VerifyFn,
    draft: Module,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[Any, Any] | None:
    """Returns the proposer of a draft that runs on its target's own state.

    ``None`` for every other draft, which its method's proposer runs. The
    route refuses the ``head`` score source unless the method wires a
    checkpoint confidence head, so the rule lives here, not in each
    proposer.

    Raises:
        ValueError: If the config asks for the ``head`` score source and the
            method's drafter wires no confidence head.
    """
    route_error = draft_score_source_route_error(
        wired_head=wires_head_score(
            target_arch, speculative.speculative_method or ""
        ),
        score_source=speculative.draft_score_source,
    )
    if route_error is not None:
        raise ValueError(route_error)
    return _adapter(target_arch, speculative.speculative_method).block_proposer(
        verify, draft, draft_config, speculative
    )


def sequential_proposer(
    target_arch: str,
    verify: VerifyFn,
    draft: Module,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> SequentialProposer[Any] | None:
    """Returns the proposer of a one-token-per-step draft.

    The draft runs on its target's own module.

    ``None`` for every other draft, which its method's proposer runs.
    """
    return _adapter(
        target_arch, speculative.speculative_method
    ).sequential_proposer(verify, draft, draft_config, speculative)
