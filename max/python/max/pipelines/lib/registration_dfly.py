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
"""Builds a DFly2 drafter's architecture entry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from max.graph.weights import WeightData, WeightsFormat
from max.nn import Module
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.modeling.config_enums import SupportedEncoding
from max.pipelines.modeling.types import PipelineTask, PipelineTokenizer
from max.pipelines.speculative import SpeculativeConfig
from transformers import PreTrainedConfig

from .arch_lookup import SupportedArchitecture
from .graph_specs import GraphRole
from .interfaces.arch_config import ArchConfig
from .interfaces.pipeline_model import ModelLoadContext
from .registration_draft import DraftRegistration, TargetHiddenStates
from .weight_transform import WeightRule

__all__ = ["NoOwnKvDraftConfig", "dfly_draft_arch"]


class NoOwnKvDraftConfig:
    """A DFly2 drafter's config mixin: no KV leaf of its own.

    A marker mixin: a draft config that subclasses it owns no KV leaf, so
    the shared KV tree grows no draft child. It replaces a
    ``construct_kv_params`` override, which cannot share a class with the
    target's own method since their return types differ.
    """


def _target_hidden_states(
    speculative: object, draft_config: object
) -> TargetHiddenStates:
    """Names no target layers: the verify taps what the drafter reads."""
    del speculative, draft_config
    return TargetHiddenStates(
        tap=TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True)
    )


def dfly_draft_arch(
    *,
    name: str,
    drafter: type[Module[..., Any]],
    config: type[ArchConfig],
    configure: Callable[[ModelLoadContext, Mapping[str, WeightData]], object],
    target_hidden_states: Callable[
        [SpeculativeConfig, Any], TargetHiddenStates
    ] = _target_hidden_states,
    weight_rules: Callable[[PreTrainedConfig], Sequence[WeightRule]],
    default_encoding: SupportedEncoding,
    supported_encodings: set[SupportedEncoding],
    example_repo_ids: Sequence[str],
    context_type: type[TextContext],
    tokenizer: Callable[..., PipelineTokenizer[Any, Any, Any]],
    checkpoint_draft_width: (
        Callable[[SpeculativeConfig, Any, Any], int] | None
    ) = None,
) -> SupportedArchitecture:
    """Builds a DFly2 drafter's architecture entry.

    The drafter ships either inside its target's checkpoint, which has
    no config of its own, or as its own checkpoint beside the target's
    (the export's ``draft_model``); spec decoding names this
    architecture from the target's either way. The registration is the
    shared machinery; the config class and weight rules are the
    model's.

    ``checkpoint_draft_width`` returns the draft width the checkpoint
    was trained for, so an omitted ``--num-speculative-tokens`` resolves
    instead of leaving the pipeline config at ``None``.
    ``target_hidden_states`` names the target layers the verify captures
    for the drafter; the default names none.
    """
    return SupportedArchitecture(
        name=name,
        task=PipelineTask.TEXT_GENERATION,
        example_repo_ids=list(example_repo_ids),
        default_encoding=default_encoding,
        supported_encodings=supported_encodings,
        multi_gpu_supported=True,
        modules={GraphRole.DRAFT: drafter},
        draft=DraftRegistration(
            method="dfly",
            configure=configure,
            target_hidden_states=target_hidden_states,
        ),
        tokenizer=tokenizer,
        context_type=context_type,
        default_weights_format=WeightsFormat.safetensors,
        weight_rules=weight_rules,
        use_weight_rules=True,
        config=config,
        checkpoint_draft_width=checkpoint_draft_width,
    )
