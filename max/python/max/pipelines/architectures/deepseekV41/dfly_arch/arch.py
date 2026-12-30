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
"""Registers the DeepSeek-V4.1 DFly2 drafter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from max.graph.weights import WeightData
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_dfly import (
    NoOwnKvDraftConfig,
    dfly_draft_arch,
)
from max.pipelines.lib.registration_draft import TargetHiddenStates
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import narrow_draft_config
from max.pipelines.speculative.spec_target import NORMALIZED_FINAL_TAP
from max.tensor import defaults

from ..dfly import V41DFlyConfig, V41DFlyDrafter, draft_config, draft_plan
from ..layers.rope import RopeParams
from ..model_config import DeepseekV41Config
from ..tokenizer import DeepseekV41Tokenizer
from ..weight_adapters import deepseek_v41_dfly_weight_rules

__all__ = [
    "DeepseekV41DFlyDraft",
    "DeepseekV41DFlyDraftArchConfig",
    "configure_dfly_draft",
    "deepseekV41_dfly_draft_arch",
    "dfly_draft_width",
    "routed_experts",
]


@dataclass(kw_only=True)
class DeepseekV41DFlyDraftArchConfig(NoOwnKvDraftConfig, DeepseekV41Config):
    """The drafter's config: its target's, with no cache of its own."""

    rope: RopeParams | None = None
    """The compressed regime the drafter's own schedule ropes at."""

    @property
    def mask_token_id(self) -> int:
        """Fills the block past its bonus token."""
        dfly = self.dfly
        if dfly is None:
            raise ValueError(
                "the drafter's config carries no dfly block, so it names"
                " no mask token"
            )
        return dfly.mask_token_id


def routed_experts(state_dict: Mapping[str, WeightData]) -> int:
    """Returns the routed-expert count off a draft layer's gate rows.

    Raises:
        ValueError: If the state dict names no draft gate.
    """
    gate = state_dict.get("layers.0.ffn.gate.weight")
    if gate is None:
        raise ValueError(
            "the drafter's state dict names no layers.0.ffn.gate.weight, so"
            " it states no routed-expert count"
        )
    return int(gate.shape[0])


def _dfly_block(huggingface_config: object) -> object:
    """The top-level ``dfly_config`` block, the one the parse reads."""
    return getattr(huggingface_config, "dfly_config", None)


def dfly_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: object,
    draft_huggingface_config: object | None,
) -> int:
    """The DFly2 draft width: the trained block, less its bonus token.

    Raises:
        ValueError: If neither checkpoint carries a ``dfly_config`` block,
            or a different ``num_speculative_tokens`` is requested.
    """
    config = draft_huggingface_config or target_huggingface_config
    dfly = _dfly_block(config)
    if not isinstance(dfly, Mapping):
        raise ValueError(
            "a V4.1 DFly2 drafter declares its block in a dfly_config"
            f" block, but this checkpoint's config carries {dfly!r}"
        )
    width = int(dfly["block_size"]) - 1
    requested = speculative.num_speculative_tokens
    if requested is not None and requested != width:
        raise ValueError(
            "DeepSeek-V4.1 DFly2 drafts exactly block_size - 1 = "
            f"{width} tokens per step (the block the checkpoint was trained"
            f" with); got num_speculative_tokens={requested}"
        )
    return width


def configure_dfly_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> DeepseekV41Config:
    """Returns the target's config narrowed to the drafter.

    The trunk supplies every field the drafter runs on. Only the
    ``dfly_config`` block, the rope schedule and the gate-row count come
    off the drafter's own checkpoint, whose config misstates its MoE and
    its dense precision. No quantization parse sees that checkpoint.

    Raises:
        ValueError: If the speculative config or the target's KV params
            are missing, the drafter's config carries no ``dfly_config``
            block, or the served width passes the trained block.
    """
    pipeline_config = context.pipeline_config
    speculative = pipeline_config.speculative
    if speculative is None:
        raise ValueError("a DFly2 drafter runs only inside a spec pairing")
    kv_params = context.kv_params
    if not isinstance(kv_params, MultiKVCacheParams):
        raise ValueError(
            "a DFly2 drafter reads the target's KV leaves; got"
            f" {type(kv_params).__name__}"
        )
    checkpoint = pipeline_config.draft_model or pipeline_config.model
    hf_config = checkpoint.huggingface_config
    if hf_config is None:
        raise ValueError("the drafter's checkpoint carries no config")
    dfly = V41DFlyConfig.from_hf(
        hf_config, routed_experts=routed_experts(state_dict)
    )
    width = speculative.draft_width
    narrowed = narrow_draft_config(
        block_size=dfly.block_size,
        target_index_topk=dfly.index_topk,
        num_draft_tokens=width,
    )
    # The graph bakes the served block, not the trained one.
    dfly = replace(dfly, block_size=narrowed.block_size)
    config = DeepseekV41DFlyDraftArchConfig.initialize(
        pipeline_config, max_seq_len=context.max_seq_len
    )
    return replace(
        draft_config(config, dfly, width),
        dfly=dfly,
        kv_params=kv_params,
        raw_checkpoint_weights=True,
        rope=RopeParams.from_text_config(
            DeepseekV41Config.get_text_config(hf_config)
        ),
    )


class DeepseekV41DFlyDraft(V41DFlyDrafter):
    """The DFly2 drafter, constructed on the mesh the framework sets.

    The narrowed config names its own block and paired slots, so the plan
    rebuilds from it; every weight of the drafter is a checkpoint leaf.
    """

    def __init__(self, config: DeepseekV41DFlyDraftArchConfig) -> None:
        dfly = config.dfly
        if dfly is None:
            raise ValueError("the DFly2 drafter's config carries no dfly block")
        rope = config.rope
        if rope is None:
            raise ValueError(
                "the DFly2 drafter's config carries no rope schedule"
            )
        super().__init__(
            config,
            dfly,
            draft_plan(dfly, dfly.block_size - 1),
            defaults()[1],
            rope=rope,
            data_parallel_degree=config.data_parallel_degree,
        )


def _target_hidden_states(
    speculative: SpeculativeConfig, draft_config: DeepseekV41Config
) -> TargetHiddenStates:
    """Returns the trunk's own tap list, which a block verify needs.

    The dfly verify taps the paired layers' selections itself, so this
    only keeps the trunk's collection contract: the trunk builds only
    its configured ``dspark_target_layer_ids``. Without those ids it
    declares the final normalized tap, as the generic registration does.
    """
    del speculative
    layers = tuple(draft_config.target_layer_ids)
    tap = (
        NORMALIZED_FINAL_TAP
        if not layers
        else TapSpec(layers, rows=LogitRows.ALL, per_device=True)
    )
    return TargetHiddenStates(tap=tap)


_base_dfly_arch = dfly_draft_arch(
    name="DFlyDeepseekV41DraftModel_ModuleV3",
    drafter=DeepseekV41DFlyDraft,
    config=DeepseekV41DFlyDraftArchConfig,
    configure=configure_dfly_draft,
    weight_rules=deepseek_v41_dfly_weight_rules,
    # The drafter checkpoint is BF16; the entry describes the drafter,
    # not the target.
    default_encoding="bfloat16",
    supported_encodings={"bfloat16"},
    example_repo_ids=["AngelSlim/DS-V4.1-Flash-DFly2-B6"],
    context_type=TextContext,
    tokenizer=DeepseekV41Tokenizer,
)

_registration = _base_dfly_arch.draft
if _registration is None:
    raise RuntimeError(
        "dfly_draft_arch always builds the draft registration this entry"
        " narrows"
    )
deepseekV41_dfly_draft_arch = replace(
    _base_dfly_arch,
    draft=replace(_registration, target_hidden_states=_target_hidden_states),
    checkpoint_draft_width=dfly_draft_width,
)
