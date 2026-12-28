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
"""The EAGLE3 draft's registration: its config, its cache and its weights."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NoReturn

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams
from max.pipelines.kv_cache.config import KVCacheConfig
from max.pipelines.lib import (
    Ignore,
    MAXModelConfig,
    PipelineConfig,
    WeightRenaming,
    WeightRule,
)
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.lib.registration_draft import DraftRegistration
from max.pipelines.speculative import SpeculativeConfig
from transformers import PreTrainedConfig
from typing_extensions import Self

from .draft import Eagle3Draft, Eagle3DraftConfig

__all__ = [
    "Eagle3DraftArchConfig",
    "configure_eagle3_draft",
    "eagle3_draft_registration",
    "eagle3_draft_weight_rules",
]

logger = logging.getLogger("max.pipelines")


def _head_dim(huggingface_config: PreTrainedConfig) -> int:
    head_dim = getattr(huggingface_config, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    return int(huggingface_config.hidden_size) // int(
        huggingface_config.num_attention_heads
    )


@dataclass
class Eagle3DraftArchConfig(ArchConfigWithBoundedMaxSeqLen):
    """The draft architecture's config: its sequence bound and its cache."""

    max_seq_len: int

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Records the sequence length the pipeline resolved."""
        del pipeline_config, model_config
        return cls(max_seq_len=max_seq_len)

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParams:
        """Returns the draft's one-layer cache, in bfloat16.

        The draft attends in bfloat16 whatever its target caches in, and
        flash attention reads its cache in the dtype of its queries.
        """
        del cache_dtype
        return kv_cache_config.to_params(
            dtype=DType.bfloat16,
            n_kv_heads=int(huggingface_config.num_key_value_heads),
            head_dim=_head_dim(huggingface_config),
            num_layers=1,
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            is_mla=False,
            num_q_heads=int(huggingface_config.num_attention_heads),
            speculative_method=getattr(
                pipeline_config.speculative, "speculative_method", None
            ),
        )


def _captured(ids: Sequence[int]) -> tuple[int, ...]:
    """Returns the layers whose outputs the target captures for ``ids``.

    An EAGLE3 id names the input of a target layer, as vLLM reads it: the
    output of the layer before it.

    Raises:
        ValueError: If an id names the first layer's input, the
            embeddings, which the target doesn't capture.
    """
    if any(i < 1 for i in ids):
        raise ValueError(
            "An EAGLE3 draft's target layers name each captured layer's"
            " successor, and 0 names the embeddings, which the target"
            f" doesn't capture. Got {list(ids)}."
        )
    return tuple(i - 1 for i in ids)


def _declared_layer_ids(
    huggingface_config: PreTrainedConfig,
) -> tuple[int, ...]:
    """Returns the target layers the checkpoint says it was trained on.

    They are ``eagle_config.eagle_aux_hidden_state_layer_ids``.
    """
    eagle = getattr(huggingface_config, "eagle_config", None)
    if isinstance(eagle, Mapping):
        ids = eagle.get("eagle_aux_hidden_state_layer_ids")
    else:
        ids = getattr(eagle, "eagle_aux_hidden_state_layer_ids", None)
    return tuple(int(i) for i in ids or ())


def _default_layer_ids(target_layers: int, captures: int) -> tuple[int, ...]:
    """Returns vLLM's default target layers for ``captures`` of them.

    Raises:
        ValueError: If ``fc`` joins neither two nor three layers, or the
            target is too shallow for the defaults.
    """
    if target_layers <= 4:
        raise ValueError(
            f"An EAGLE3 draft needs more than 4 target layers, got"
            f" {target_layers}."
        )
    if captures == 2:
        return (2, target_layers - 3)
    if captures == 3:
        return (2, target_layers // 2, target_layers - 3)
    raise ValueError(
        f"An EAGLE3 draft's fc joins 2 or 3 target layers, got {captures}."
    )


def _check_plain_rope(huggingface_config: PreTrainedConfig) -> None:
    """Refuses a checkpoint whose RoPE the draft doesn't apply.

    The draft rotates every head dimension at its ``rope_theta``, unscaled.

    Raises:
        ValueError: If the checkpoint scales its RoPE or rotates only part of
            each head.
    """
    params = getattr(huggingface_config, "rope_parameters", None)
    params = params if isinstance(params, Mapping) else {}
    scaling = getattr(huggingface_config, "rope_scaling", None) or params
    rope_type = scaling.get("rope_type", scaling.get("type"))
    if rope_type not in (None, "default"):
        raise ValueError(
            "The ModuleV3 EAGLE3 draft applies plain RoPE, but its checkpoint"
            f" scales it with rope_type {rope_type!r}."
        )
    factor = getattr(
        huggingface_config,
        "partial_rotary_factor",
        params.get("partial_rotary_factor"),
    )
    if factor is not None and float(factor) != 1.0:
        raise ValueError(
            "The ModuleV3 EAGLE3 draft rotates every head dimension, but its"
            f" checkpoint rotates a {factor} part of each."
        )


def _sliding_window(
    override: int | None, huggingface_config: PreTrainedConfig
) -> int | None:
    """Returns the window the draft attends within.

    The draft model's ``sliding_window``, which ``--model-override
    draft.sliding_window=N`` sets, overrides the checkpoint's. A value that
    isn't positive turns the window off.
    """
    window = (
        override
        if override is not None
        else getattr(huggingface_config, "sliding_window", None)
    )
    return int(window) if window is not None and int(window) > 0 else None


def configure_eagle3_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> Eagle3DraftConfig:
    """Returns the draft's config, from its checkpoint and its target's depth.

    A checkpoint that names no target layers takes vLLM's defaults for the
    target's depth. The target captures the output of the layer before each
    one, which is its input.

    Raises:
        ValueError: If ``fc`` doesn't join whole hidden states, the named
            layers don't match its width or name the embeddings, the
            checkpoint's vocabulary differs from its target's, or it scales
            its RoPE.
    """
    pipeline_config = context.pipeline_config
    draft_model = pipeline_config.draft_model
    assert draft_model is not None
    hf = draft_model.huggingface_config
    _check_plain_rope(hf)
    hidden = int(hf.hidden_size)
    fc_in = int(state_dict["fc.weight"].shape[1])
    if fc_in % hidden:
        raise ValueError(
            f"The EAGLE3 draft's fc takes {fc_in} features, not a whole"
            f" number of {hidden}-wide hidden states."
        )
    captures = fc_in // hidden
    target = pipeline_config.model.huggingface_config.get_text_config()
    layer_ids = _declared_layer_ids(hf)
    if not layer_ids:
        layer_ids = _default_layer_ids(int(target.num_hidden_layers), captures)
        logger.warning(
            "The EAGLE3 draft names no eagle_config."
            "eagle_aux_hidden_state_layer_ids; it reads vLLM's default target"
            " layers %s.",
            list(layer_ids),
        )
    if len(layer_ids) != captures:
        raise ValueError(
            f"The EAGLE3 draft's fc joins {captures} hidden states, but it"
            f" names target layers {list(layer_ids)}."
        )
    vocab_size = int(target.vocab_size)
    for field_name in ("vocab_size", "draft_vocab_size"):
        size = getattr(hf, field_name, None)
        if size is not None and int(size) != vocab_size:
            raise ValueError(
                f"The EAGLE3 draft's {field_name} is {size}, but its target's"
                f" vocabulary has {vocab_size} tokens, which the ModuleV3"
                " draft doesn't map."
            )
    kv_params = context.kv_params
    assert isinstance(kv_params, KVCacheParams)
    return Eagle3DraftConfig(
        hidden_size=hidden,
        num_attention_heads=int(hf.num_attention_heads),
        num_key_value_heads=int(hf.num_key_value_heads),
        head_dim=_head_dim(hf),
        intermediate_size=int(hf.intermediate_size),
        vocab_size=vocab_size,
        rms_norm_eps=float(hf.rms_norm_eps),
        rope_theta=float(get_rope_theta(hf)),
        max_seq_len=context.max_seq_len,
        kv_params=kv_params,
        target_layer_ids=_captured(layer_ids),
        fc_bias="fc.bias" in state_dict,
        fc_norm=bool(getattr(hf, "fc_norm", False)),
        norm_output=bool(getattr(hf, "norm_output", False)),
        lm_head="lm_head.weight" in state_dict,
        sliding_window=_sliding_window(draft_model.sliding_window, hf),
    )


def _target_proposer(
    module: Eagle3Draft,
    config: Eagle3DraftConfig,
    *,
    speculative: SpeculativeConfig,
    takes_distributed_inputs: bool,
    target_text_config: PreTrainedConfig,
) -> NoReturn:
    """Refuses a target whose adapter has no EAGLE3 proposer.

    The draft reads its target's embeddings and captured layers as the
    target places them, which only the target's adapter knows.

    Raises:
        ValueError: Always.
    """
    del module, config, speculative, takes_distributed_inputs
    del target_text_config
    raise ValueError(
        "The ModuleV3 EAGLE3 draft runs only through its target adapter's"
        " proposer, and this target's adapter has none."
    )


eagle3_draft_registration = DraftRegistration[Eagle3Draft, Eagle3DraftConfig](
    method="eagle",
    configure=configure_eagle3_draft,
    create_proposer=_target_proposer,
    # A checkpoint without a head scores with its target's.
    optional_weights=frozenset({"lm_head.weight"}),
)


def eagle3_draft_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that rename an EAGLE3 checkpoint's weights.

    The rules give each weight the draft's name for it. Exports name the
    decoder layer ``midlayer`` or put the weights under ``model.``. The draft
    embeds with its target's table, and over its target's whole vocabulary
    it needs no id maps.
    """
    del huggingface_config
    return (
        Ignore(
            r"^(?:model\.)?embed_tokens\.",
            reason="the draft embeds with its target's table",
        ),
        Ignore(
            r"^(?:model\.)?d2t$",
            reason="a full-vocabulary draft maps every id to itself",
        ),
        Ignore(
            r"^(?:model\.)?t2d$",
            reason="only training reads the target-to-draft id map",
        ),
        WeightRenaming(r"^model\.", ""),
        WeightRenaming(r"^midlayer\.", "layers.0."),
    )
