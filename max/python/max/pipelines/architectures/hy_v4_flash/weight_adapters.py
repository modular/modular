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
"""Maps the Hy4-flash checkpoint onto the ModuleV3 modules.

The modules declare every tensor under the checkpoint's own name below the
``model.`` prefix, so the rules mostly drop what the text graph does not use
and give the text model its module path.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PretrainedConfig

from .quant import quantization_config


def hy_v4_flash_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map a Hy4-flash checkpoint onto the decoder.

    Args:
        huggingface_config: The checkpoint's config.
    """
    # The FP8 checkpoint stores the fused expert stacks as bare parameters and
    # their scales beside them; the modules declare each as a quantized tensor.
    experts = (
        (
            WeightRenaming(
                r"\.mlp\.experts\.(gate_up_proj|down_proj)$",
                r".mlp.experts.\1.weight",
            ),
            WeightRenaming(
                r"\.mlp\.experts\.(gate_up_proj|down_proj)_scale_inv$",
                r".mlp.experts.\1.weight_scale_inv",
            ),
        )
        if quantization_config(huggingface_config) is not None
        else ()
    )
    return (
        Ignore(r"^vit\.", reason="the vision tower, which stage 2 serves"),
        Ignore(
            r"^model\.dfly_layers\.",
            reason="the DFly draft layers, which the draft architecture loads",
        ),
        Ignore(
            r"\.engram_layer\.lookup_table$",
            reason="the Engram token map, which the host hash reads",
        ),
        WeightRenaming(
            r"\.hc_(attn|mlp)_layer\.hc_pre\.hc_(fn|base|scale)$",
            r".hc_\1.\2",
        ),
        WeightRenaming(
            r"\.mlp\.post_fc2_norm\.weight$", ".post_mlp_layernorm.weight"
        ),
        WeightRenaming(
            r"\.engram_layer\.unified_per_hc_scales\.(\d+)$",
            r".engram_layer.unified_per_hc_scales.\1.weight",
        ),
        *experts,
        WeightRenaming(
            r"^model\.hc_head\.hc_head_", "language_model.hc_head.hc_"
        ),
        WeightRenaming(r"^model\.", "language_model."),
        WeightRenaming(r"^lm_head\.", "language_model.lm_head."),
    )


def hy_v4_flash_dfly_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map ``model.dfly_layers.*`` onto the drafter.

    The drafter ships in the target's checkpoint and reads the target's
    embedding and head.

    Args:
        huggingface_config: The checkpoint's config.
    """
    del huggingface_config
    return (
        Ignore(
            r"^(?:model\.(?:layers|embed_tokens|norm|hc_head)|lm_head|vit)\.",
            reason="the target's weights, which the target's rules name",
        ),
        Ignore(
            r"^model\.dfly_layers\.confidence_head\.",
            reason="the head of adaptive verification, which no step runs",
        ),
        WeightRenaming(r"^model\.dfly_layers\.final_norm\.", "norm."),
        WeightRenaming(r"^model\.dfly_layers\.(\d+)\.", r"layers.\1."),
        WeightRenaming(r"^model\.dfly_layers\.", ""),
    )
