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
"""Llama 3's ModuleV3 checkpoint adapters and their graph naming."""

from __future__ import annotations

from typing import Any
from unittest.mock import NonCallableMock

from max.graph.weights import WeightsFormat
from max.pipelines.architectures.llama3_modulev3 import llama_modulev3_arch
from max.pipelines.architectures.llama3_modulev3 import (
    weight_adapters as modulev3_weight_adapters,
)
from max.pipelines.lib import WeightTransform
from transformers import LlamaConfig

# Every tensor name of meta-llama/Llama-3.1-8B-Instruct, with one layer.
_CHECKPOINT_NAMES = (
    "model.embed_tokens.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.norm.weight",
    "lm_head.weight",
)


def _weight_mock() -> NonCallableMock:
    weight = NonCallableMock()
    weight.data.return_value = "mock_weight_data"
    return weight


def test_modulev3_rules_name_what_the_converter_did() -> None:
    state_dict = {name: _weight_mock() for name in _CHECKPOINT_NAMES}
    adapter = llama_modulev3_arch.checkpoint_adapters(
        LlamaConfig(), artifact_export=False
    )[WeightsFormat.safetensors]
    assert isinstance(adapter, WeightTransform)

    converted = modulev3_weight_adapters.convert_safetensor_state_dict(
        state_dict  # type: ignore[arg-type]
    )

    assert adapter(state_dict).keys() == converted.keys()


def test_gguf_checkpoint_keeps_its_converter() -> None:
    adapters = llama_modulev3_arch.checkpoint_adapters(
        LlamaConfig(), artifact_export=False
    )

    assert (
        adapters[WeightsFormat.gguf]
        is llama_modulev3_arch.weight_adapters[WeightsFormat.gguf]
    )


def test_gguf_state_dict_maps_onto_the_language_model_tree() -> None:
    state_dict: dict[str, Any] = {
        "blk.0.attn_q.weight": _weight_mock(),
        "blk.0.attn_k.weight": _weight_mock(),
        "blk.0.attn_v.weight": _weight_mock(),
        "output.weight": _weight_mock(),
        "rope_freqs.weight": _weight_mock(),
    }

    converted = modulev3_weight_adapters.convert_gguf_state_dict(state_dict)

    assert "language_model.layers.0.self_attn.q_proj.weight" in converted
    assert "language_model.layers.0.self_attn.k_proj.weight" in converted
    assert "language_model.layers.0.self_attn.v_proj.weight" in converted
    assert "language_model.lm_head.weight" in converted
    # The decoder computes the rope frequencies, so the baked-in tensor is
    # dropped.
    assert "rope_freqs.weight" not in converted
