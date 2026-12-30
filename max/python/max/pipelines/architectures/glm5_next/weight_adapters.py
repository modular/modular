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
"""Maps a GLM-5.3-Flash checkpoint onto the ModuleV3 module tree.

The modules hold every tensor as the checkpoint stores it, in its dtype and
shape, so the rules only rename and drop. The vision tower's weights land
under ``vision_encoder.``, the prefix the config's ``weight_prefixes`` hands
the ``VISION`` module.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PreTrainedConfig

from .checkpoint import mtp_quantization_config

__all__ = [
    "VISION_WEIGHT_PREFIX",
    "glm5_next_dfly_weight_rules",
    "glm5_next_mtp_weight_rules",
    "glm5_next_weight_rules",
    "glm5_next_with_mtp_weight_rules",
    "mtp_checkpoint_layer",
]

VISION_WEIGHT_PREFIX = "vision_encoder."
"""Where the vision tower's weights land, for the ``VISION`` module."""

_MLA_RAW = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
"""MLA projections the module holds as raw tensors."""

_UNQUANTIZED_RAW = re.compile(
    rf"layers\.(\d+)\.self_attn\.({'|'.join(_MLA_RAW)})$"
)

_VISION_RULES: tuple[WeightRule, ...] = (
    WeightRenaming(r"^model\.visual\.", VISION_WEIGHT_PREFIX),
    # The tower's fused QKV loads into the attention's `qkv_proj`.
    WeightRenaming(r"^(vision_encoder\..*)\.attn\.qkv\.", r"\1.attn.qkv_proj."),
)

_PREFIX_RULES: tuple[WeightRule, ...] = (
    WeightRenaming(r"^model\.language_model\.", "language_model."),
    WeightRenaming(r"^model\.", "language_model."),
    WeightRenaming(r"^lm_head\.", "language_model.lm_head."),
)


def _num_hidden_layers(huggingface_config: PreTrainedConfig) -> int:
    text_config = getattr(huggingface_config, "text_config", huggingface_config)
    return int(text_config.num_hidden_layers)


def mtp_checkpoint_layer(huggingface_config: PreTrainedConfig) -> str:
    """Returns the pattern the MTP layer's checkpoint names start with.

    The layer ships past the decoder's last one.

    Args:
        huggingface_config: The checkpoint's config.
    """
    return (
        rf"^model\.(?:language_model\.)?layers\."
        rf"{_num_hidden_layers(huggingface_config)}\."
    )


def _listed_raw_projections(
    quantization: Mapping[str, Any],
) -> dict[str, set[str]]:
    """Returns the layers ``modules_to_not_convert`` lists, by MLA projection."""
    layers: dict[str, set[str]] = {}
    for module in quantization.get("modules_to_not_convert") or ():
        if (match := _UNQUANTIZED_RAW.search(module)) is not None:
            layers.setdefault(match.group(2), set()).add(match.group(1))
    return layers


def _raw_projection_rules(
    huggingface_config: PreTrainedConfig,
) -> tuple[WeightRule, ...]:
    """Returns the renames of the MLA projections held as bare tensors.

    A quantized projection keeps its checkpoint names beside its scales. An
    FP8 checkpoint is mixed precision layer by layer and lists the
    projections it leaves unquantized. Any other checkpoint quantizes none,
    but in an MTP layer its ``mtp_quantization_config`` quantizes.
    """
    quantization = getattr(huggingface_config, "quantization_config", None)
    if not quantization or quantization.get("quant_method") != "fp8":
        rules: list[WeightRule] = [
            WeightRenaming(
                rf"(\.self_attn\.(?:{'|'.join(_MLA_RAW)}))\.weight$", r"\1"
            )
        ]
        if (mtp := mtp_quantization_config(huggingface_config)) is not None:
            layer = str(_num_hidden_layers(huggingface_config))
            raw = _listed_raw_projections(mtp)
            quantized = [p for p in _MLA_RAW if layer not in raw.get(p, ())]
            if quantized:
                # Gives the MTP layer's quantized projections back the name
                # the rename above took.
                rules.append(
                    WeightRenaming(
                        rf"(\.layers\.{layer}\.self_attn\."
                        rf"(?:{'|'.join(quantized)}))$",
                        r"\1.weight",
                    )
                )
        return tuple(rules)
    layers = _listed_raw_projections(quantization)
    return tuple(
        WeightRenaming(
            rf"(\.layers\.(?:{'|'.join(sorted(ids, key=int))})"
            rf"\.self_attn\.{projection})\.weight$",
            r"\1",
        )
        for projection, ids in sorted(layers.items())
    )


def _layer_rules(
    huggingface_config: PreTrainedConfig,
) -> tuple[WeightRule, ...]:
    """Returns the renames of a decoder layer's weights."""
    return (
        # The mHC sites are flat tensors in the checkpoint, modules here.
        WeightRenaming(r"\.(hc_attn|hc_ffn)_(fn|base|scale)$", r".\1.hc_\2"),
        WeightRenaming(r"\.mlp\.gate\.weight$", ".mlp.gate.gate_score.weight"),
        WeightRenaming(
            r"\.self_attn\.kv_a_layernorm\.weight$",
            ".self_attn.kv_a_proj_layernorm",
        ),
        # The k-pool gate is a bare `[128, 4096]` tensor applied as a linear.
        WeightRenaming(
            r"\.indexer\.index_kpool_compress_gate$",
            ".indexer.index_kpool_compress_gate.weight",
        ),
        # KDA's depthwise convs are held as raw tensors.
        WeightRenaming(
            r"\.self_attn\.([qkv])_conv1d\.weight$", r".self_attn.\1_conv1d"
        ),
        *_raw_projection_rules(huggingface_config),
    )


def glm5_next_with_mtp_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the decoder's and the vision tower's rules, keeping the MTP layer.

    The layer stays under ``language_model.layers.{num_hidden_layers}.``, so
    the draft's builder reads the precision map off the whole checkpoint.

    Args:
        huggingface_config: The checkpoint's config.
    """
    return (
        *_VISION_RULES,
        *_layer_rules(huggingface_config),
        *_PREFIX_RULES,
    )


def glm5_next_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map a GLM-5.3-Flash checkpoint onto the model.

    The checkpoint's MTP layer, past the decoder's last one, is left out:
    the draft loads it.

    Args:
        huggingface_config: The checkpoint's config.
    """
    return (
        Ignore(
            mtp_checkpoint_layer(huggingface_config),
            reason="the MTP layer, which the draft loads",
        ),
        *glm5_next_with_mtp_weight_rules(huggingface_config),
    )


def glm5_next_mtp_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that name the MTP layer as the draft's module does.

    The layer ships in the target's checkpoint, past the target's last
    layer. Its own embedding and head are left to the target's.

    Args:
        huggingface_config: The checkpoint's config.
    """
    layer = mtp_checkpoint_layer(huggingface_config)
    return (
        # Before the layer moves, while the unquantized projections still
        # carry its index.
        *_layer_rules(huggingface_config),
        WeightRenaming(layer + r"shared_head\.norm\.", "shared_head_norm."),
        WeightRenaming(layer + r"(enorm|hnorm|eh_proj)\.", r"\1."),
        WeightRenaming(layer, "decoder_layer."),
        Ignore(
            r"^(?:model|lm_head)\.",
            reason="the target's weights, which the target's rules name",
        ),
    )


def glm5_next_dfly_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that name the DFly2 drafter as its module does.

    The drafter ships in its own checkpoint, whose layers sit under
    ``model.layers.`` beside the target's own spelling. Its embedding and
    head are the target's, which the proposer shares.

    Args:
        huggingface_config: The drafter checkpoint's config.
    """
    return (
        # The mHC sites and the MLA projections, the target's own spellings.
        *_layer_rules(huggingface_config),
        WeightRenaming(r"^model\.layers\.", "layers."),
        # The attentive term nests under ``attention.``; the
        # specific rule must fire before the general one.
        WeightRenaming(
            r"^model\.hidden_correction\.attention\.", "hidden_correction."
        ),
        WeightRenaming(r"^model\.hidden_correction\.", "hidden_correction."),
        WeightRenaming(r"^model\.mtp_fusion\.", "mtp_fusion."),
        WeightRenaming(r"^model\.final_norm\.", "final_norm."),
        Ignore(
            r"^(?:model\.(?:embed_tokens|norm|visual)|lm_head)\.",
            reason="the target's weights, which the target's rules name",
        ),
    )
