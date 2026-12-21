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
"""Checkpoint names map onto the ModuleV3 GLM-5.3-Flash module tree.

The checkpoint is mixed precision layer by layer: an FP8 projection keeps its
checkpoint names, and the config lists the projections left unquantized. Every
KDA layer has a BF16 ``q_proj`` that the DeepSeek naming would mistake for an
MLA projection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from unittest.mock import NonCallableMock

import numpy as np
import numpy.typing as npt
import pytest
from max.dtype import DType
from max.graph.weights import WeightData, Weights
from max.pipelines.architectures.glm5_next.checkpoint import (
    _stored_dtype,
    check_raw_projections,
    mtp_quantization_config,
)
from max.pipelines.architectures.glm5_next.weight_adapters import (
    glm5_next_dfly_weight_rules,
    glm5_next_mtp_weight_rules,
    glm5_next_weight_rules,
    glm5_next_with_mtp_weight_rules,
)
from max.pipelines.lib import WeightRule, WeightTransform
from transformers import PreTrainedConfig

_LM = "model.language_model."


def _weight(
    name: str, shape: tuple[int, ...], dtype: npt.DTypeLike = np.float32
) -> Weights:
    weight = NonCallableMock()
    weight.data.return_value = WeightData.from_numpy(
        np.zeros(shape, dtype=dtype), name
    )
    return weight


def _adapt(
    names: Mapping[str, tuple[int, ...]],
    rules: Sequence[WeightRule],
    dtype: npt.DTypeLike = np.float32,
) -> dict[str, WeightData]:
    state = {name: _weight(name, shape, dtype) for name, shape in names.items()}
    return WeightTransform(rules)(state)


def _convert(
    names: Mapping[str, tuple[int, ...]],
    dtype: npt.DTypeLike = np.float32,
    not_converted: Sequence[str] = ("model.layers.3.self_attn.kv_b_proj",),
) -> dict[str, WeightData]:
    config = PreTrainedConfig(
        text_config=PreTrainedConfig(num_hidden_layers=4),
        quantization_config={
            "quant_method": "fp8",
            "modules_to_not_convert": list(not_converted),
        },
    )
    return _adapt(names, glm5_next_weight_rules(config), dtype)


def test_mixed_precision_names() -> None:
    out = _convert(
        {
            f"{_LM}layers.0.self_attn.q_proj.weight": (8, 4),
            f"{_LM}layers.0.self_attn.q_conv1d.weight": (8, 1, 4),
            f"{_LM}layers.0.mlp.gate_proj.weight": (8, 4),
            f"{_LM}layers.0.mlp.gate_proj.weight_scale_inv": (1, 1),
            f"{_LM}layers.3.self_attn.q_a_proj.weight": (8, 4),
            f"{_LM}layers.3.self_attn.q_a_proj.weight_scale_inv": (1, 1),
            f"{_LM}layers.3.self_attn.kv_b_proj.weight": (8, 4),
            f"{_LM}layers.3.self_attn.o_proj.weight": (4, 8),
            f"{_LM}layers.3.self_attn.o_proj.weight_scale_inv": (1, 1),
            f"{_LM}layers.3.self_attn.kv_a_layernorm.weight": (4,),
            f"{_LM}layers.3.self_attn.indexer.index_kpool_compress_gate": (
                8,
                4,
            ),
            f"{_LM}layers.3.mlp.gate.weight": (16, 4),
            "lm_head.weight": (16, 4),
        }
    )
    lm = "language_model."
    assert set(out) == {
        # A BF16 KDA projection is a plain linear, whatever its name.
        f"{lm}layers.0.self_attn.q_proj.weight",
        f"{lm}layers.0.self_attn.q_conv1d",
        f"{lm}layers.0.mlp.gate_proj.weight",
        f"{lm}layers.0.mlp.gate_proj.weight_scale_inv",
        # A BF16 raw MLA projection drops `.weight`; an FP8 one keeps its
        # checkpoint names, as a linear does.
        f"{lm}layers.3.self_attn.q_a_proj.weight",
        f"{lm}layers.3.self_attn.q_a_proj.weight_scale_inv",
        f"{lm}layers.3.self_attn.kv_b_proj",
        f"{lm}layers.3.self_attn.o_proj.weight",
        f"{lm}layers.3.self_attn.o_proj.weight_scale_inv",
        f"{lm}layers.3.self_attn.kv_a_proj_layernorm",
        f"{lm}layers.3.self_attn.indexer.index_kpool_compress_gate.weight",
        f"{lm}layers.3.mlp.gate.gate_score.weight",
        f"{lm}lm_head.weight",
    }
    # The depthwise conv keeps the checkpoint's shape.
    assert list(out[f"{lm}layers.0.self_attn.q_conv1d"].shape) == [8, 1, 4]


def test_raw_projections_must_match_their_scales() -> None:
    """A bare MLA projection is one without a scale, whichever way the
    checkpoint's ``modules_to_not_convert`` disagrees."""
    names = {
        f"{_LM}layers.3.self_attn.kv_b_proj.weight": (8, 4),
        f"{_LM}layers.3.self_attn.q_a_proj.weight": (8, 4),
        f"{_LM}layers.3.self_attn.q_a_proj.weight_scale_inv": (1, 1),
    }
    check_raw_projections(_convert(names))
    with pytest.raises(ValueError, match="omits"):
        check_raw_projections(_convert(names, not_converted=()))
    with pytest.raises(ValueError, match="lists"):
        check_raw_projections(
            _convert(
                names,
                not_converted=(
                    "model.layers.3.self_attn.kv_b_proj",
                    "model.layers.3.self_attn.q_a_proj",
                ),
            )
        )


def test_an_fp8_mtp_layer_keeps_its_quantized_names() -> None:
    """An NVFP4 checkpoint whose MTP layer is blockwise FP8 names that
    layer's quantized projections as the FP8 checkpoint does, and every other
    MLA projection bare."""
    names = {
        f"{_LM}layers.3.self_attn.q_a_proj.weight": (8, 4),
        f"{_LM}layers.3.self_attn.kv_b_proj.weight": (8, 4),
        f"{_LM}layers.4.self_attn.q_a_proj.weight": (8, 4),
        f"{_LM}layers.4.self_attn.q_a_proj.weight_scale_inv": (1, 1),
        f"{_LM}layers.4.self_attn.kv_b_proj.weight": (8, 4),
    }
    config = PreTrainedConfig(
        text_config=PreTrainedConfig(num_hidden_layers=4),
        quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"},
        mtp_quantization_config={
            "quant_method": "fp8",
            "modules_to_not_convert": [f"{_LM}layers.4.self_attn.kv_b_proj"],
        },
    )
    lm = "language_model."
    out = _adapt(names, glm5_next_with_mtp_weight_rules(config))
    check_raw_projections(out)
    assert set(out) == {
        f"{lm}layers.3.self_attn.q_a_proj",
        f"{lm}layers.3.self_attn.kv_b_proj",
        f"{lm}layers.4.self_attn.q_a_proj.weight",
        f"{lm}layers.4.self_attn.q_a_proj.weight_scale_inv",
        f"{lm}layers.4.self_attn.kv_b_proj",
    }
    assert set(_adapt(names, glm5_next_mtp_weight_rules(config))) == {
        "decoder_layer.self_attn.q_a_proj.weight",
        "decoder_layer.self_attn.q_a_proj.weight_scale_inv",
        "decoder_layer.self_attn.kv_b_proj",
    }


@pytest.mark.parametrize(
    "quantization, mtp, match",
    [
        ({"quant_method": "modelopt"}, {"quant_method": "modelopt"}, "'fp8'"),
        ({"quant_method": "fp8"}, {"quant_method": "fp8"}, "drop its"),
    ],
)
def test_an_mtp_quantization_config_must_be_fp8_beside_another_format(
    quantization: dict[str, str], mtp: dict[str, str], match: str
) -> None:
    config = PreTrainedConfig(
        text_config=PreTrainedConfig(num_hidden_layers=4),
        quantization_config=quantization,
        mtp_quantization_config=mtp,
    )
    with pytest.raises(ValueError, match=match):
        mtp_quantization_config(config)


def test_mhc_sites_keep_the_checkpoint_dtype() -> None:
    """The modules hold every tensor in the dtype the checkpoint stores."""
    out = _convert(
        {
            f"{_LM}layers.0.hc_attn_fn": (24, 16),
            f"{_LM}layers.0.hc_ffn_base": (24,),
            f"{_LM}layers.0.self_attn.o_norm.weight": (2,),
        },
        np.float16,
    )
    lm = "language_model."
    assert set(out) == {
        f"{lm}layers.0.hc_attn.hc_fn",
        f"{lm}layers.0.hc_ffn.hc_base",
        f"{lm}layers.0.self_attn.o_norm.weight",
    }
    assert all(w.dtype == DType.float16 for w in out.values())


def test_stored_dtype() -> None:
    """One checkpoint dtype is shared by every site; a mix is rejected."""

    def hc_fn(dtype: DType) -> WeightData:
        return WeightData.from_numpy(np.zeros((2, 2), np.float32), "w").astype(
            dtype
        )

    assert _stored_dtype({}, ".hc_fn", DType.float32) == DType.float32
    assert (
        _stored_dtype(
            {
                "layers.0.hc_attn.hc_fn": hc_fn(DType.bfloat16),
                "layers.0.hc_ffn.hc_fn": hc_fn(DType.bfloat16),
            },
            ".hc_fn",
            DType.float32,
        )
        == DType.bfloat16
    )
    with pytest.raises(ValueError, match="mixes"):
        _stored_dtype(
            {
                "layers.0.hc_attn.hc_fn": hc_fn(DType.bfloat16),
                "layers.1.hc_attn.hc_fn": hc_fn(DType.float32),
            },
            ".hc_fn",
            DType.float32,
        )


def test_drops_mtp_layer() -> None:
    out = _convert(
        {
            f"{_LM}layers.4.input_layernorm.weight": (4,),
            f"{_LM}norm.weight": (4,),
        }
    )
    assert set(out) == {"language_model.norm.weight"}


def test_vision_tower_loads_under_the_vision_prefix() -> None:
    """The tower's weights keep the checkpoint's shapes: the module flattens
    the Conv3d patch projection and the merge conv itself."""
    out = _convert(
        {
            "model.visual.patch_embed.proj.weight": (8, 3, 2, 2, 2),
            "model.visual.blocks.0.attn.qkv.weight": (12, 4),
            "model.visual.blocks.0.attn.qkv.bias": (12,),
            "model.visual.downsample.weight": (4, 4, 2, 2),
        }
    )
    shapes = {name: [int(d) for d in out[name].shape] for name in out}
    assert shapes == {
        "vision_encoder.patch_embed.proj.weight": [8, 3, 2, 2, 2],
        "vision_encoder.blocks.0.attn.qkv_proj.weight": [12, 4],
        "vision_encoder.blocks.0.attn.qkv_proj.bias": [12],
        "vision_encoder.downsample.weight": [4, 4, 2, 2],
    }


def test_the_dfly_rules_name_the_drafter_and_drop_the_target() -> None:
    """A drafter layer takes the target's layer renames under ``layers.``,
    the attentive term's nested name included; the target's embedding and
    head are dropped."""
    names = {
        "model.layers.0.hc_attn_fn": (24, 16),
        "model.layers.0.self_attn.kv_a_layernorm.weight": (2,),
        "model.layers.0.mlp.down_proj.weight": (2, 2),
        "model.hidden_correction.attention.q_in.weight": (2, 2),
        "model.hidden_correction.gate_proj.weight": (2, 2),
        "model.mtp_fusion.proj.weight": (2, 2),
        "model.final_norm.weight": (2,),
        "model.embed_tokens.weight": (2, 2),
        "lm_head.weight": (2, 2),
    }
    assert set(
        _adapt(names, glm5_next_dfly_weight_rules(PreTrainedConfig()))
    ) == {
        "layers.0.hc_attn.hc_fn",
        "layers.0.self_attn.kv_a_proj_layernorm",
        "layers.0.mlp.down_proj.weight",
        "hidden_correction.q_in.weight",
        "hidden_correction.gate_proj.weight",
        "mtp_fusion.proj.weight",
        "final_norm.weight",
    }
