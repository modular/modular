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
"""Registers the GLM-5.3-Flash DFly2 drafter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from max.graph.weights import WeightData
from max.nn.kv_cache import MultiKVCacheParams
from max.pipelines.context import TextContext
from max.pipelines.lib import WeightTransform
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_dfly import (
    NoOwnKvDraftConfig,
    dfly_draft_arch,
)
from max.pipelines.lib.utils import parse_state_dict_from_weights
from max.pipelines.weights import resolve_hf_quant_config

from ..dfly import Glm5NextDFlyDrafter, draft_config
from ..model_config import Glm5NextConfig
from ..tokenizer import Glm5NextTokenizer
from ..weight_adapters import glm5_next_dfly_weight_rules

__all__ = [
    "Glm5NextDFlyDraftArchConfig",
    "configure_dfly_draft",
    "glm5_next_dfly_draft_arch",
]


class Glm5NextDFlyDraftArchConfig(NoOwnKvDraftConfig, Glm5NextConfig):
    """The drafter's config: its target's, with no cache of its own."""

    @property
    def mask_token_id(self) -> int:
        """Fills the block past its bonus token."""
        dfly = self.dfly
        if dfly is None:
            raise ValueError(
                "the drafter's config carries no dflash_config block, so"
                " it names no mask token"
            )
        return dfly.mask_token_id


def configure_dfly_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> Glm5NextConfig:
    """Returns the target's config narrowed to the drafter.

    The precision map is read off the drafter's own checkpoint, whose
    BF16 experts force the BF16 dispatch the narrowing spells. The
    drafter runs over the target's KV params, which ``context`` names.

    Raises:
        ValueError: If the checkpoint ships no ``dflash_config`` block.
    """
    pipeline_config = context.pipeline_config
    speculative = pipeline_config.speculative
    assert speculative is not None
    kv_params = context.kv_params
    assert isinstance(kv_params, MultiKVCacheParams)
    # The drafter's own checkpoint carries the ``dflash_config`` block;
    # the target's config, which ``context`` names, does not.
    checkpoint = pipeline_config.draft_model or pipeline_config.model
    hf_config = checkpoint.huggingface_config
    config = Glm5NextDFlyDraftArchConfig.initialize(
        pipeline_config, max_seq_len=context.max_seq_len
    )
    # The drafter's own declarations, not the target's: the
    # BF16 drafter ships no quantization config (the parse
    # returns None), and its sparse-attention layers take their
    # dense or MoE feed-forward split from its own expert fields.
    config = replace(
        config,
        hf_quantization_config=resolve_hf_quant_config(hf_config, {}),
        first_k_dense_replace=hf_config.first_k_dense_replace,
        n_routed_experts=hf_config.n_routed_experts,
        num_experts_per_tok=hf_config.num_experts_per_tok,
    )
    config = config.finalize(
        hf_config,
        parse_state_dict_from_weights(
            pipeline_config,
            context.weights,
            WeightTransform(glm5_next_dfly_weight_rules(hf_config)),
        ),
        ModelOutputConfig(),
    )
    # The trained block bias width lives only in the state
    # dict; the post-rules key is the rules' own output
    # spelling, and finalize has grafted the dfly block.
    dfly = config.dfly
    assert dfly is not None
    config.dfly = replace(
        dfly,
        block_bias_width=int(
            state_dict["hidden_correction.block_gate_bias"].shape[1]
        ),
    )
    config.kv_params = kv_params
    return draft_config(config, speculative.draft_width)


glm5_next_dfly_draft_arch = dfly_draft_arch(
    name="DFlyGlm53DraftModel_ModuleV3",
    drafter=Glm5NextDFlyDrafter,
    config=Glm5NextDFlyDraftArchConfig,
    configure=configure_dfly_draft,
    weight_rules=glm5_next_dfly_weight_rules,
    # The drafter checkpoint is BF16; the entry describes the
    # drafter, not the target (the dflash2_qwen3_5_modulev3
    # sibling form).
    default_encoding="bfloat16",
    supported_encodings={"bfloat16"},
    example_repo_ids=["AngelSlim/GLM-5.3-Flash-DFly2-B6"],
    context_type=TextContext,
    tokenizer=Glm5NextTokenizer,
)
