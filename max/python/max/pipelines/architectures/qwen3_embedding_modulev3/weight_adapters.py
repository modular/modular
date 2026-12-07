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
"""Maps Qwen3 embedding checkpoint names onto the encoder's tree."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from max.graph.weights import WeightData, Weights

_SAFETENSOR_MAPPING = {
    "model.": "language_model.",
    "lm_head": "language_model.lm_head",
}

_GGUF_MAPPING = {
    "token_embd": "language_model.embed_tokens",
    "blk": "language_model.layers",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_v": "self_attn.v_proj",
    "attn_k": "self_attn.k_proj",
    "attn_output": "self_attn.o_proj",
    "output.weight": "language_model.lm_head.weight",
    "output_norm": "language_model.norm",
}


def _rename_safetensor_weights(
    state_dict: dict[str, Weights],
) -> dict[str, WeightData]:
    new_state_dict: dict[str, WeightData] = {}
    for weight_name, value in state_dict.items():
        max_name: str = weight_name
        for before, after in _SAFETENSOR_MAPPING.items():
            max_name = max_name.replace(before, after)
        new_state_dict[max_name] = value.data()
    return new_state_dict


def _rename_gguf_weights(
    state_dict: dict[str, Weights],
) -> dict[str, WeightData]:
    new_state_dict: dict[str, WeightData] = {}
    for gguf_name, value in state_dict.items():
        max_name = gguf_name
        for before, after in _GGUF_MAPPING.items():
            max_name = max_name.replace(before, after)
        new_state_dict[max_name] = value.data()

    # GGUF bakes `rope_freqs` into the weights file; we compute them at runtime.
    new_state_dict.pop("rope_freqs.weight", None)

    return new_state_dict


def _for_encoder(state_dict: Mapping[str, WeightData]) -> dict[str, WeightData]:
    # Qwen3-Embedding checkpoints name their weights without the `model.`
    # prefix the renames map to `language_model.`, so add it where it is
    # missing. The encoder projects no logits, so `lm_head` is dropped.
    return {
        name
        if name.startswith("language_model.")
        else f"language_model.{name}": value
        for name, value in state_dict.items()
        if "lm_head" not in name
    }


def convert_safetensor_state_dict(
    state_dict: dict[str, Weights], **kwargs: Any
) -> dict[str, WeightData]:
    """Maps the checkpoint's safetensors names onto the encoder."""
    return _for_encoder(_rename_safetensor_weights(state_dict))


def convert_gguf_state_dict(
    state_dict: dict[str, Weights], **kwargs: Any
) -> dict[str, WeightData]:
    """Maps the checkpoint's GGUF names onto the encoder."""
    return _for_encoder(_rename_gguf_weights(state_dict))
