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
"""How a decoder cut into pipeline stages builds, one stage after another.

:func:`plan_stages` checks that a model builds stages and speculates on the
last of them, and cuts its decoder. :meth:`StagePlan.configs` then gives each
stage's config in stage order, each after the first carrying what the stage
before it hands on, which a trace of that stage gives.

The package does not import this module: it builds pipelines through the
pipeline registry, which imports models that import the package.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from max.graph import TensorType
from max.tree import Tree

from .. import memory_ledger
from ..graph_specs import GraphRole
from ..module_registration import ModuleV3DecoderPipelineModel
from ..pipeline_stage import PipelineStage
from ..registry import PIPELINE_REGISTRY
from .contract import PipelinedModel, StageTraced
from .partition import (
    partition_spec,
    pipeline_stages,
    split_layers,
    stage_pipeline_config,
)

if TYPE_CHECKING:
    from ..arch_lookup import SupportedArchitecture
    from ..config import PipelineConfig


# Only the first stage embeds tokens, so only it encodes images; only the
# last stage turns hidden states into tokens, so only it samples.
POSITIONAL_ROLES = frozenset(
    (GraphRole.VISION, GraphRole.SAMPLER, GraphRole.SAMPLER_BITMASK)
)
"""The graph roles one pipeline stage runs by its position: the first
stage's vision graph and the last stage's samplers. A graph of any other
role is the stage's own."""


@dataclass(frozen=True)
class StagePlan:
    """How a decoder cut into pipeline stages builds.

    Args:
        stages: The stages, in stage order, before each knows what the stage
            before it hands on.
        earlier_config: The config the stages before the last build.
        last_config: The config the last stage builds.
    """

    stages: tuple[PipelineStage, ...]
    earlier_config: PipelineConfig
    last_config: PipelineConfig

    @property
    def partition(self) -> tuple[int, ...]:
        """Each stage's decoder layer count, in stage order."""
        return tuple(len(stage.layers) for stage in self.stages)

    def configs(self) -> Iterator[PipelineConfig]:
        """Yields the config each stage builds from, in stage order.

        A stage after the first takes what the stage before it hands on, so
        once it yields a stage's config, this traces that stage for the types
        (:func:`_boundary_types`).

        Raises:
            RuntimeError: If a stage's trace ends without
                :class:`StageTraced`.
        """
        boundary_types: Tree[TensorType] | None = None
        for stage in self.stages:
            stage = replace(stage, boundary_types=boundary_types)
            base = self.last_config if stage.is_last else self.earlier_config
            yield stage_pipeline_config(base, stage)
            if not stage.is_last:
                boundary_types = _boundary_types(
                    stage_pipeline_config(base, replace(stage, trace_only=True))
                )


def plan_stages(
    pipeline_config: PipelineConfig,
    target_config: PipelineConfig | None,
    partition: Sequence[int],
) -> StagePlan:
    """Returns how ``pipeline_config``'s decoder builds cut into ``partition``.

    Without a draft model every stage builds from ``pipeline_config``. A
    draft speculates on the last stage, which builds the fused
    verify-and-draft graph from ``pipeline_config``, and the stages before it
    build from ``target_config`` and compute a verify row's drafts as tokens.

    Args:
        pipeline_config: The config that builds the whole model.
        target_config: With a draft model, ``pipeline_config`` validated
            without it, so the target keeps its own architecture. ``None``
            without one.
        partition: Each stage's decoder layer count, in stage order.

    Raises:
        TypeError: If the target's config does not say where its decoder may
            be cut.
        ValueError: If ``partition`` has fewer than two stages, the target
            does not build pipeline stages, a draft without speculation
            names a target whose stages don't write its context, the draft
            does not speculate on the last stage or holds a shorter context than the max length,
            or ``partition`` does not cut the decoder where the architecture
            allows.
    """
    if len(partition) < 2:
        raise ValueError(
            f"A pipeline partition cuts the decoder into two or more stages,"
            f" got {list(partition)}"
        )
    architecture = pipeline_config.models.main_architecture_name
    task = PIPELINE_REGISTRY.retrieve_pipeline_task(architecture)
    target_arch = PIPELINE_REGISTRY.architecture_for_config(
        target_config or pipeline_config, task
    )
    if target_arch is None or _pipelined_model(target_arch) is None:
        graph_arch = PIPELINE_REGISTRY.retrieve_architecture(
            architecture_name=architecture, prefer_module_v3=False, task=task
        )
        # TODO(MAX-1033): Drop the hint when no graph API model builds
        # stages.
        hint = (
            "; its graph API architecture does, with --no-prefer-module-v3"
            if pipeline_config.runtime.prefer_module_v3
            and _pipelined_model(graph_arch) is not None
            else ""
        )
        name = architecture if target_arch is None else target_arch.name
        raise ValueError(f"{name} does not build pipeline stages{hint}")
    # Only the stages' configs carry a pipeline stage, so this asks the rest
    # of what module_registration.writes_draft_context asks of them.
    if (
        pipeline_config.draft_model is not None
        and pipeline_config.speculative is None
    ) and not (
        isinstance(target_arch.pipeline_model, type)
        and issubclass(target_arch.pipeline_model, ModuleV3DecoderPipelineModel)
    ):
        # Its stages would build without the draft's context, so a decoder
        # that speculates would find no draft cache to import.
        raise ValueError(
            f"{target_arch.name}'s pipeline stages don't write a draft's"
            " context: only a registered ModuleV3 decoder's do. Pass its"
            " ModuleV3 architecture (--custom-architectures), or export"
            " without --draft-model-path."
        )
    earlier = pipeline_config
    if pipeline_config.speculative is not None:
        assert target_config is not None, "a draft needs the target's config"
        spec_model = _pipelined_model(
            PIPELINE_REGISTRY.architecture_for_config(pipeline_config, task)
        )
        error = (
            spec_model.stage_speculation_error(pipeline_config)
            if spec_model is not None
            else f"{target_arch.name} does not speculate on a pipeline stage"
        )
        if error is not None:
            raise ValueError(error)
        # The draft's own context limit would lower the last stage's max
        # length below the stages before it.
        draft = pipeline_config.draft_model
        max_length = pipeline_config.model.max_length
        if (
            draft is not None
            and draft.max_length is not None
            and max_length is not None
            and draft.max_length < max_length
        ):
            raise ValueError(
                f"The draft model holds {draft.max_length} tokens of context,"
                f" fewer than the max length of {max_length}; pass a"
                " --max-length the draft holds"
            )
        earlier = target_config
    spec = partition_spec(target_arch, pipeline_config.model.huggingface_config)
    sizes = split_layers(spec, len(partition), list(partition))
    # The stages before a speculating last stage build without the
    # speculative config, so they learn its draft slots from the partition.
    draft_slots = spec.draft_slots if pipeline_config.speculative else 0
    return StagePlan(
        tuple(pipeline_stages(sizes, draft_slots)), earlier, pipeline_config
    )


def _pipelined_model(
    arch: SupportedArchitecture | None,
) -> type[PipelinedModel[Any]] | None:
    """Returns ``arch``'s pipeline model if it builds pipeline stages."""
    model = arch.pipeline_model if arch is not None else None
    if isinstance(model, type) and issubclass(model, PipelinedModel):
        return model
    return None


def _boundary_types(config: PipelineConfig) -> Tree[TensorType]:
    """Returns what the trace-only stage of ``config`` hands the next stage.

    The stage's build ends with :class:`StageTraced` once its graph knows the
    types, before anything compiles or sizes a cache, so it measures no
    memory.

    Raises:
        RuntimeError: If the build ends without :class:`StageTraced`.
    """
    task = PIPELINE_REGISTRY.retrieve_pipeline_task(
        config.models.main_architecture_name
    )
    with memory_ledger.measuring_off():
        try:
            PIPELINE_REGISTRY.retrieve_factory(config, task=task).factory()
        except StageTraced as traced:
            return traced.boundary_types
    stage = config.model.pipeline_stage
    raise RuntimeError(
        f"Pipeline stage {stage.index if stage else 0} built without tracing"
        " what it hands the next stage."
    )
