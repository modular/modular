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
"""Checkpoint precision policy shared by GLM-5.3 config and weight adaptation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from max.dtype import DType
from max.graph.weights import WeightData
from transformers import PretrainedConfig

from .quantization import Glm5NextQuantScheme, parse_quant_scheme

# FP8's block scale and NVFP4's per-tensor scale each mark a quantized
# projection exactly once.
_V3_SCALE = re.compile(
    r"^language_model\.(layers\.\d+\.(?:mlp|self_attn)\..+?)"
    r"\.weight_scale(?:_inv|_2)$"
)
_ROUTED_EXPERT = re.compile(r"^language_model\.layers\.(\d+)\.mlp\.experts\.")
_MLA_PROJECTION = re.compile(
    r"^(language_model\.layers\.\d+\.self_attn\."
    r"(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj))(\.weight)?$"
)


def _stored_dtype(
    state_dict: Mapping[str, WeightData], suffix: str, default: DType
) -> DType:
    """Returns the checkpoint dtype shared by every weight named ``*suffix``.

    The module declares one dtype for all of them, so a mix is rejected.
    """
    stored = {
        weight.dtype
        for name, weight in state_dict.items()
        if name.endswith(suffix)
    }
    if len(stored) > 1:
        raise ValueError(
            f"GLM-5.3-Flash expects every *{suffix} weight in one"
            f" dtype, but the checkpoint mixes {sorted(map(str, stored))}"
        )
    return stored.pop() if stored else default


def checkpoint_quant_scheme(
    hf_quantization_config: dict[str, Any] | None,
    declared_dtype: DType | None,
    state_dict: Mapping[str, Any],
) -> Glm5NextQuantScheme | None:
    """Resolves mixed precision from the adapted projection scales."""
    renamed = {
        f"{match.group(1)}.weight_scale": value
        for name, value in state_dict.items()
        if (match := _V3_SCALE.match(name)) is not None
    }
    moe_layers = frozenset(
        int(match.group(1))
        for name in state_dict
        if (match := _ROUTED_EXPERT.match(name)) is not None
    )
    return parse_quant_scheme(
        hf_quantization_config,
        renamed,
        declared_dtype or DType.bfloat16,
        moe_layers,
    )


def check_raw_projections(state_dict: Mapping[str, Any]) -> None:
    """Checks each MLA projection's name against its scale.

    The weight rules name a projection bare when the checkpoint's
    ``modules_to_not_convert`` lists it, while the precision map reads which
    projections carry a scale. The two have to agree.

    Raises:
        ValueError: If ``modules_to_not_convert`` lists a projection the
            checkpoint quantizes, or omits one it leaves unquantized.
    """
    for name in state_dict:
        if (match := _MLA_PROJECTION.match(name)) is None:
            continue
        projection, weight = match.groups()
        quantized = f"{projection}.weight_scale_inv" in state_dict
        if quantized != (weight is not None):
            raise ValueError(
                f"GLM-5.3-Flash ships {projection}"
                f" {'with' if quantized else 'without'} an FP8 scale, but its"
                " quantization_config.modules_to_not_convert"
                f" {'lists' if quantized else 'omits'} it"
            )


def mtp_quantization_config(
    huggingface_config: PretrainedConfig,
) -> dict[str, Any] | None:
    """Returns the MTP layer's own quantization config, if the checkpoint has one.

    NVIDIA's NVFP4 export keeps its MTP layer in bf16 and has no such key. A
    variant of it that carries the FP8 checkpoint's MTP layer, in blockwise
    FP8 with that layer's scales, names the layer's scheme under a top-level
    ``mtp_quantization_config``, in the FP8 checkpoint's
    ``quantization_config`` format. MAX reads the key; no tool in this
    repository writes it.

    Raises:
        ValueError: If ``mtp_quantization_config`` declares a quant method
            other than ``"fp8"``, or the checkpoint is FP8 throughout.
    """
    config = getattr(huggingface_config, "mtp_quantization_config", None)
    if config is None:
        return None
    if not isinstance(config, dict) or config.get("quant_method") != "fp8":
        raise ValueError(
            "GLM-5.3-Flash reads an mtp_quantization_config only in the FP8"
            f" checkpoint's format, with quant_method 'fp8'; got {config!r}"
        )
    base = getattr(huggingface_config, "quantization_config", None) or {}
    if base.get("quant_method") == "fp8":
        raise ValueError(
            "GLM-5.3-Flash's FP8 checkpoint quantizes its MTP layer through"
            " its quantization_config; drop its mtp_quantization_config"
        )
    return config
