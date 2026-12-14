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
"""The rules that map a Laguna checkpoint onto the ModuleV3 decoder.

Every released Laguna checkpoint mixes precisions per layer and module: an
NVFP4 projection ships compressed-tensors' ``weight_packed``, ``weight_scale``,
``weight_global_scale`` and ``input_global_scale``, a bf16 one a plain
``weight``. The decoder declares each quantized projection under the
checkpoint's scale names, so the rules only rename the packed weight, apply
Laguna's structural renames and nest everything under ``language_model.``.
The decoder declares the global scales in the shape the checkpoint stores
them and reads them as scalars in the graph.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.dtype import DType
from max.pipelines.lib.weight_transform import (
    Bitcast,
    Ignore,
    WeightRenaming,
    WeightRule,
)
from transformers import PretrainedConfig

from .model_config import MODULEV3_PREFIX


def laguna_weight_rules(
    huggingface_config: PretrainedConfig | None = None,
) -> Sequence[WeightRule]:
    """Returns the rules that map a Laguna checkpoint onto the decoder.

    Args:
        huggingface_config: The checkpoint's config, which no rule reads.
    """
    del huggingface_config
    return (
        Ignore(
            r"\.[kv]_scale$",
            reason="static FP8 KV-cache scales; the cache stores FP8 unscaled",
        ),
        WeightRenaming(r"^model\.", ""),
        WeightRenaming(r"\.weight_packed", ".weight"),
        WeightRenaming(r"\.mlp\.gate\.weight", ".mlp.gate.gate_score.weight"),
        WeightRenaming(
            r"\.mlp\.experts\.e_score_correction_bias",
            ".mlp.gate.e_score_correction_bias",
        ),
        WeightRenaming(r"\.mlp\.shared_expert\.", ".mlp.shared_experts."),
        # Some exporters store the e4m3 block scales as raw bytes.
        Bitcast(r"\.weight_scale$", src=DType.uint8, dst=DType.float8_e4m3fn),
        WeightRenaming.prefix(MODULEV3_PREFIX),
    )
