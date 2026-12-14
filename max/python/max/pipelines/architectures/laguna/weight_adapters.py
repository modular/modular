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
"""The rules that map a Laguna checkpoint onto the graph-API decoder.

Every released Laguna checkpoint mixes precisions: some linear layers ship
compressed-tensors NVFP4 weights, the rest ship a plain ``.weight`` tensor.
Which is which varies per layer and per module, but the rules rename by
suffix and so never have to know. Per-layer precision is resolved downstream in
:meth:`~max.pipelines.architectures.laguna.model.LagunaModel._resolve_nvfp4_quant_config`,
from the scales the checkpoint ships.

An NVFP4 Linear carries four tensors:

.. code-block:: text

    weight_packed        packed FP4 (uint8, two fp4 per byte)
    weight_scale         per-group (16) FP8-e4m3 scale
    weight_global_scale  FP32 global scale
    input_global_scale   FP32 activation scale

MAX's ``MoEQuantized`` / ``Linear(quant_config=...)`` declare each expert's
projection as a per-expert quantized Linear expecting ``.weight`` (packed),
``.weight_scale``, and the global scales under their stored names, which the
layers invert in the graph. So the NVFP4 mapping is one suffix rename, and a
``uint8`` block scale is relabeled ``float8_e4m3fn``.

The bf16 modules carry an unsuffixed ``.weight`` and keep their names:
attention (q/k/v/o/g_proj), norms, router gates, correction biases, and
whichever dense MLPs, shared experts and routed experts a given checkpoint left
unquantized.

Beyond the suffixes, the rules strip the ``model.`` prefix and apply the
Laguna structural renames (router gate, expert correction bias, shared-expert
pluralization). The checkpoint's static FP8 KV-cache scales
``self_attn.{k,v}_scale`` are ignored: MAX computes KV-cache scales
dynamically at runtime and never consumes checkpoint static scales.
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
        Bitcast(r"\.weight_scale$", src=DType.uint8, dst=DType.float8_e4m3fn),
    )
