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

"""Rules that map a Muse Spark checkpoint onto its registered modules."""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.architectures.muse_glimmer.weight_adapters import (
    muse_glimmer_weight_rules,
)
from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PretrainedConfig

from .model_config import parse_nvfp4

__all__ = ["muse_spark_weight_rules"]


def muse_spark_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map a Muse Spark checkpoint onto its modules.

    The text model's weights go under ``decoder.`` and the vision tower's
    under ``vision.``, the prefixes each registered module takes its weights
    from. The audio tower is not served.

    Args:
        huggingface_config: The checkpoint's config, whose
            ``quantization_config`` names the layers with packed NVFP4
            expert stacks.
    """
    rules: list[WeightRule] = [
        Ignore(r"^model\.audio_tower\.", "audio input is not served"),
        *muse_glimmer_weight_rules(huggingface_config),
        # `MoEGate` holds the router as `gate_score`, and `experts` is a
        # module list, so the norm every expert shares moves up to the MoE.
        WeightRenaming(r"\.mlp\.gate\.weight$", ".mlp.gate.gate_score.weight"),
        WeightRenaming(
            r"\.mlp\.experts\.post_expert_norm\.", ".mlp.post_expert_norm."
        ),
    ]
    quantization_config = getattr(
        huggingface_config, "quantization_config", None
    )
    if quantization_config is None:
        # A BF16 checkpoint has no packed stacks, and no config to read a
        # layer set from.
        return tuple(rules)
    nvfp4 = parse_nvfp4(
        quantization_config, huggingface_config.text_config.num_hidden_layers
    )
    for suffix, leaf in (
        ("_weight_scale_2", ".weight_scale_2"),
        ("_weight_scale", ".weight_scale"),
        ("_input_scale", ".input_scale"),
    ):
        rules.append(
            WeightRenaming(
                rf"\.mlp\.experts\.(gate_up_proj|down_proj){suffix}$",
                rf".mlp.experts.\1{leaf}",
            )
        )
    quantized_layers = sorted(nvfp4.quant_config.mlp_quantized_layers)
    if not quantized_layers:
        # Every layer excluded leaves no alternation to anchor the rename.
        return tuple(rules)
    layers = "|".join(str(i) for i in quantized_layers)
    rules.append(
        WeightRenaming(
            rf"^(decoder\.language_model\.layers\.)({layers})\.mlp\.experts\."
            r"(gate_up_proj|down_proj)$",
            r"\1\2.mlp.experts.\3.weight",
        )
    )
    return tuple(rules)
