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
"""Checks Hy4-flash's weight rules.

The weight rules run against one name per pattern of the published
checkpoint's index.
"""

from types import SimpleNamespace
from unittest.mock import NonCallableMock

import numpy as np
import pytest
from max.driver import Buffer
from max.dtype import DType
from max.graph.type import Shape
from max.graph.weights import WeightData
from max.nn.outputs import LogitRows
from max.pipelines.architectures.hy_v4_flash.model_config import (
    HYV4FlashConfig,
)
from max.pipelines.architectures.hy_v4_flash.weight_adapters import (
    hy_v4_flash_weight_rules,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.weight_transform import WeightTransform

_L = "model.layers.3."
_T = "language_model.layers.3."

# Checkpoint name -> the decoder's name.
_KEPT = {
    "model.embed_tokens.weight": "language_model.embed_tokens.weight",
    "model.norm.weight": "language_model.norm.weight",
    "lm_head.weight": "language_model.lm_head.weight",
    "model.layers.0.mlp.post_fc2_norm.weight": (
        "language_model.layers.0.post_mlp_layernorm.weight"
    ),
    "model.hc_head.hc_head_fn": "language_model.hc_head.hc_fn",
    _L + "hc_attn_layer.hc_pre.hc_scale": _T + "hc_attn.scale",
    _L + "hc_mlp_layer.hc_pre.hc_base": _T + "hc_mlp.base",
    _L + "self_attn.kv_a_layernorm.weight": _T
    + "self_attn.kv_a_layernorm.weight",
    _L + "self_attn.learnable_sink_param": _T
    + "self_attn.learnable_sink_param",
    _L + "self_attn.compressed_indexer.key_value_projection.weight": (
        _T + "self_attn.compressed_indexer.key_value_projection.weight"
    ),
    _L + "self_attn.compressed_indexer.intra_group_ape": (
        _T + "self_attn.compressed_indexer.intra_group_ape"
    ),
    _L + "mlp.gate.e_score_correction_bias": _T
    + "mlp.gate.e_score_correction_bias",
    _L + "mlp.experts.gate_up_proj": _T + "mlp.experts.gate_up_proj",
    _L + "mlp.routed_expert_down_proj.weight": (
        _T + "mlp.routed_expert_down_proj.weight"
    ),
    _L + "engram_layer.unified_per_hc_scales.2": (
        _T + "engram_layer.unified_per_hc_scales.2.weight"
    ),
    _L + "engram_layer.multi_head_embedding.embedding.weight": (
        _T + "engram_layer.multi_head_embedding.embedding.weight"
    ),
}

_DROPPED = [
    "vit.layers.0.input_layernorm.weight",
    "model.dfly_layers.0.self_attn.q_a_proj.weight",
    _L + "engram_layer.lookup_table",
]


# The FP8 checkpoint stores the fused expert stacks as bare parameters.
_FP8_KEPT = {
    _L + "mlp.experts.gate_up_proj": _T + "mlp.experts.gate_up_proj.weight",
    _L + "mlp.experts.gate_up_proj_scale_inv": (
        _T + "mlp.experts.gate_up_proj.weight_scale_inv"
    ),
    _L + "mlp.experts.down_proj": _T + "mlp.experts.down_proj.weight",
    _L + "mlp.experts.down_proj_scale_inv": (
        _T + "mlp.experts.down_proj.weight_scale_inv"
    ),
    _L + "self_attn.o_proj.weight_scale_inv": (
        _T + "self_attn.o_proj.weight_scale_inv"
    ),
}


def _config(fp8: bool) -> SimpleNamespace:
    quantization = {"quant_method": "fp8"} if fp8 else None
    return SimpleNamespace(
        text_config=SimpleNamespace(quantization_config=quantization)
    )


def _weights(names: list[str]) -> dict[str, NonCallableMock]:
    out = {}
    for name in names:
        buffer = Buffer.from_numpy(np.zeros((2, 4), dtype=np.uint16)).view(
            DType.bfloat16
        )
        weight = NonCallableMock()
        weight.data.return_value = WeightData(
            buffer, name, DType.bfloat16, Shape((2, 4))
        )
        out[name] = weight
    return out


def test_the_weight_rules_keep_the_decoders_tensors_and_drop_the_rest() -> None:
    transform = WeightTransform(hy_v4_flash_weight_rules(_config(fp8=False)))
    adapted = transform(_weights([*_KEPT, *_DROPPED]))
    assert sorted(adapted) == sorted(_KEPT.values())


def test_the_fp8_checkpoint_names_the_expert_stacks_as_quantized_weights() -> (
    None
):
    transform = WeightTransform(hy_v4_flash_weight_rules(_config(fp8=True)))
    kept = {**_KEPT, **_FP8_KEPT}
    adapted = transform(_weights([*kept, *_DROPPED]))
    assert sorted(adapted) == sorted(kept.values())


def test_finalize_refuses_verify_rows_without_a_tap() -> None:
    """Only the speculative verify, which declares its tap, reads those rows.

    The refusal fires before ``finalize`` reads the checkpoint's tables, so
    an uninitialized instance exercises the gate without a model build.
    """
    config = object.__new__(HYV4FlashConfig)
    with pytest.raises(ValueError, match="speculative verify"):
        config.finalize(
            SimpleNamespace(),
            {},
            ModelOutputConfig(logit_row_kind=LogitRows.VERIFY),
        )
