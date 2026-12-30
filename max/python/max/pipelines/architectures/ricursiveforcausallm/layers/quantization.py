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
"""Validation and construction of Ripple's MLP-only NVFP4 scheme."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from max.dtype import DType
from max.graph.weights import WeightData
from max.nn.legacy.float8_scale_stacking import can_use_fused_mlp
from max.nn.legacy.quant_config import QuantConfig

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_REQUIRED_SUFFIXES = ("weight", "weight_scale", "weight_scale_2", "input_scale")


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"quantization_config must be a mapping, got {type(value)}")


def parse_ripple_quant_config(
    huggingface_config: Any,
    state_dict: Mapping[str, WeightData],
    num_hidden_layers: int,
    compute_dtype: DType,
) -> QuantConfig | None:
    """Reads the Ripple NVFP4 layout from the config and the weights."""
    raw = getattr(huggingface_config, "quantization_config", None)
    has_packed_weights = any(
        ".mlp." in key and key.endswith(".weight_scale_2") for key in state_dict
    )
    if not raw:
        if has_packed_weights:
            raise ValueError("packed NVFP4 weights lack quantization_config")
        return None

    quant = _mapping(raw)
    if (
        quant.get("quant_algo") != "NVFP4"
        or quant.get("quant_method") != "modelopt"
    ):
        raise ValueError("Ripple supports only modelopt NVFP4 quantization")
    groups = quant.get("config_groups", {})
    if len(groups) != 1:
        raise ValueError(f"expected one NVFP4 config group, got {list(groups)}")
    group = next(iter(groups.values()))
    for section_name in ("weights", "input_activations"):
        section = group.get(section_name, {})
        if (
            section.get("num_bits") != 4
            or section.get("type") != "float"
            or section.get("group_size") != 16
            or section.get("dynamic") is not False
        ):
            raise ValueError(
                f"unsupported Ripple NVFP4 {section_name}: {section}"
            )

    ignored = set(quant.get("ignore", ()))
    required_ignores = {"lm_head", "model.embed_tokens"} | {
        f"model.layers.{i}.self_attn*" for i in range(num_hidden_layers)
    }
    if not required_ignores.issubset(ignored):
        raise ValueError(
            "NVFP4 exclusions must preserve embeddings, head, and attention"
        )

    for layer_idx in range(num_hidden_layers):
        for projection in _PROJECTIONS:
            base = f"language_model.layers.{layer_idx}.mlp.{projection}"
            missing = [
                suffix
                for suffix in _REQUIRED_SUFFIXES
                if f"{base}.{suffix}" not in state_dict
            ]
            if missing:
                raise ValueError(
                    f"incomplete NVFP4 payload for {base}: missing {missing}"
                )
    if any(
        ".self_attn." in key
        and key.endswith(("weight_scale", "weight_scale_2", "input_scale"))
        for key in state_dict
    ):
        raise ValueError("Ripple attention must remain unquantized")

    return QuantConfig.nvfp4(
        mlp_quantized_layers=frozenset(range(num_hidden_layers)),
        attn_quantized_layers=(),
        embedding_output_dtype=compute_dtype,
        can_use_fused_mlp=can_use_fused_mlp(state_dict),
    )
