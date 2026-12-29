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

from __future__ import annotations

from typing import Any, cast
from unittest.mock import NonCallableMock

import pytest
from max.graph.weights import Weights
from max.pipelines.architectures.deepseekV3_modulev3.weight_adapters import (
    convert_safetensor_state_dict,
)
from transformers.models.deepseek_v3.configuration_deepseek_v3 import (
    DeepseekV3Config,
)

# The MTP layer sits one past the transformer stack; its weights are dropped.
MTP_LAYER = 61


def _weight() -> Weights:
    """A weight whose ``data()`` is a mock: the adapter only reads its dtype."""
    return cast(Weights, NonCallableMock())


def _state_dict(*names: str) -> dict[str, Weights]:
    return {name: _weight() for name in names}


def _config() -> DeepseekV3Config:
    return DeepseekV3Config(num_hidden_layers=MTP_LAYER)


def test_convert_safetensor_state_dict_bf16() -> None:
    """The bf16 path remaps the prefix, drops the MTP layer and the KV scales.

    A bf16 checkpoint carries no block-scaled projection, so the adapter
    takes its bf16 branch: a raw MLA projection loses its ``.weight``
    suffix, because the module holds it as a plain tensor.
    """
    state_dict = _state_dict(
        "model.layers.29.input_layernorm.weight",
        "model.layers.29.post_attention_layernorm.weight",
        "model.layers.29.self_attn.kv_a_layernorm.weight",
        "model.layers.29.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.29.self_attn.k_proj.k_scale",
        "model.layers.29.self_attn.v_proj.v_scale",
        "model.layers.61.input_layernorm.weight",
        "model.layers.61.self_attn.kv_a_proj_with_mqa.weight",
    )
    new_state_dict = convert_safetensor_state_dict(state_dict, _config())
    assert set(new_state_dict) == {
        # The HF prefix becomes the V3 module path.
        "language_model.layers.29.input_layernorm.weight",
        "language_model.layers.29.post_attention_layernorm.weight",
        # The MLA layernorm is renamed to the projection's layernorm.
        "language_model.layers.29.self_attn.kv_a_proj_layernorm",
        # A raw bf16 MLA projection drops its ``.weight`` suffix.
        "language_model.layers.29.self_attn.kv_a_proj_with_mqa",
    }


def test_convert_safetensor_state_dict_fp8() -> None:
    """An FP8 block-scaled checkpoint keeps its projection names.

    An FP8 projection is quantized, so it keys its packed data ``weight``
    beside ``weight_scale_inv`` and keeps the checkpoint name; only the
    prefix remap and the KV-scale drop apply.
    """
    state_dict = _state_dict(
        "model.layers.29.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.29.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
        "model.layers.29.self_attn.k_proj.k_scale",
        "model.layers.29.self_attn.v_proj.v_scale",
    )
    new_state_dict = convert_safetensor_state_dict(state_dict, _config())
    assert set(new_state_dict) == {
        "language_model.layers.29.self_attn.kv_a_proj_with_mqa.weight",
        "language_model.layers.29.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
    }


def test_convert_safetensor_state_dict_nvfp4() -> None:
    """An NVFP4 checkpoint takes the bf16 remap, not the FP8 one.

    NVFP4 marks itself with ``weight_scale_2`` and keeps a
    ``weight_scale_inv`` entry on an FP8-kept layer, so the dispatch has
    to prefer the NVFP4 branch; its MLA projections are bf16 and so lose
    their ``.weight`` suffix, while the scale entries are kept.
    """
    state_dict = _state_dict(
        "model.layers.29.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.29.self_attn.kv_a_proj_with_mqa.weight_scale_2",
        "model.layers.29.self_attn.k_proj.weight_scale_inv",
        "model.layers.29.self_attn.v_proj.v_scale",
    )
    new_state_dict = convert_safetensor_state_dict(state_dict, _config())
    assert set(new_state_dict) == {
        "language_model.layers.29.self_attn.kv_a_proj_with_mqa",
        "language_model.layers.29.self_attn.kv_a_proj_with_mqa.weight_scale_2",
        "language_model.layers.29.self_attn.k_proj.weight_scale_inv",
    }


def test_convert_safetensor_state_dict_drops_mtp_layer() -> None:
    """The MTP layer's weights are dropped.

    The MTP layer sits one past the transformer stack, and MAX does not
    load it; the official DeepSeek HF converter drops it too.
    """
    state_dict = _state_dict(
        "model.layers.29.self_attn.q_proj.weight",
        "model.layers.61.input_layernorm.weight",
        "model.layers.61.self_attn.q_proj.weight",
    )
    new_state_dict = convert_safetensor_state_dict(state_dict, _config())
    assert set(new_state_dict) == {
        "language_model.layers.29.self_attn.q_proj",
    }


@pytest.mark.parametrize(
    "scale_key",
    [
        "model.layers.29.self_attn.k_proj.k_scale",
        "model.layers.29.self_attn.v_proj.v_scale",
    ],
)
def test_convert_safetensor_state_dict_drops_kv_scales(scale_key: str) -> None:
    """The FP8 KV-cache static scales are dropped on every path.

    MAX reads KV cache scales from a separate configuration path, so a
    checkpoint that carries them would otherwise fail a strict load.
    """
    state_dict = _state_dict(
        "model.layers.29.self_attn.q_proj.weight",
        scale_key,
    )
    new_state_dict = convert_safetensor_state_dict(state_dict, _config())
    assert set(new_state_dict) == {
        "language_model.layers.29.self_attn.q_proj",
    }


def test_convert_safetensor_state_dict_accepts_extra_kwargs() -> None:
    """The adapter takes and ignores the kwargs the loader passes."""
    state_dict = _state_dict("model.layers.29.self_attn.q_proj.weight")
    new_state_dict = convert_safetensor_state_dict(
        state_dict,
        _config(),
        unused_kwarg=cast(Any, None),
    )
    assert set(new_state_dict) == {
        "language_model.layers.29.self_attn.q_proj",
    }
