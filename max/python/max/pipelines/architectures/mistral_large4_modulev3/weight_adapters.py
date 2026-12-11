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
"""Maps Mistral Large 4's consolidated checkpoint onto the module trees.

The checkpoint names its tensors without a ``model.`` prefix. The text
decoder sits under ``language_model.`` with the module names below; the
vision tower and projector keep the checkpoint's names, except the conv patch
embed, a raw tensor that binds ``patch_conv.weight`` as ``patch_conv``. The
modules declare each tensor as the checkpoint stores it, so the rules only
rename and drop: the FP8 block scales keep ModelOpt's 4-D layout
(:class:`~.layers.fp8_block.ModelOptFP8BlockTensor`), and the vision tower
reorders its Q and K rows in the graph (:func:`~.vision.rotate_half_rows`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PretrainedConfig

from .dspark import DSPARK_MODULE_PREFIX

__all__ = ["dspark_weight_rules", "mistral_large4_weight_rules"]

_DSPARK_PREFIX = "^" + re.escape(DSPARK_MODULE_PREFIX)

# The checkpoint's top-level text and vision subtrees, every name the DSpark
# drafter does not read.
_TARGET_PREFIXES = (
    r"^(?:layers|tok_embeddings|norm|output|lerope|vision_encoder"
    r"|pre_mm_projector_norm|patch_merger|vision_language_adapter)\."
)


def mistral_large4_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map the checkpoint onto the text and vision modules.

    Every text rule is anchored at a decoder layer or a top-level text
    tensor, so none renames a vision tower name such as
    ``vision_encoder.transformer.layers.0.attention.wq.weight``.

    Args:
        huggingface_config: The checkpoint's config, which no rule reads.
    """
    del huggingface_config
    return (
        Ignore(
            _DSPARK_PREFIX,
            reason="the DSpark drafter, which its own architecture loads",
        ),
        # The conv patch embed is a raw graph tensor, not a Linear.
        WeightRenaming(
            r"^vision_encoder\.patch_conv\.weight$", "vision_encoder.patch_conv"
        ),
        WeightRenaming(
            r"^(layers\.\d+)\.attention_norm\.", r"\1.input_layernorm."
        ),
        WeightRenaming(
            r"^(layers\.\d+)\.ffn_norm\.", r"\1.post_attention_layernorm."
        ),
        WeightRenaming(r"^(layers\.\d+)\.attention\.", r"\1.self_attn."),
        WeightRenaming(
            r"^(layers\.\d+)\.gate\.weight$", r"\1.mlp.gate.gate_score.weight"
        ),
        WeightRenaming(r"^(layers\.\d+)\.feed_forward\.", r"\1.mlp."),
        WeightRenaming(
            r"^(layers\.\d+)\.(experts|shared_experts)\.", r"\1.mlp.\2."
        ),
        WeightRenaming(r"^output\.weight$", "lm_head.weight"),
        WeightRenaming(
            r"^(layers|tok_embeddings|norm|lm_head|lerope)\.",
            r"language_model.\1.",
        ),
    )


def dspark_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map the checkpoint's ``mtp_dspark.*`` block.

    The drafter ships inside the target's checkpoint and mirrors its layout,
    so its names are the block's with the prefix stripped.

    Args:
        huggingface_config: The checkpoint's config, which no rule reads.
    """
    del huggingface_config
    return (
        Ignore(
            _TARGET_PREFIXES,
            reason="the target's weights, which the target's rules name",
        ),
        WeightRenaming(_DSPARK_PREFIX, ""),
    )
