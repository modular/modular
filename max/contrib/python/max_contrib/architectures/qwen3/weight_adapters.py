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
"""Weight adapters for Qwen3 and Qwen3-MoE models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from max.dtype import DType
from max.graph.weights import WeightData, Weights
from max.pipelines.lib import (
    MAXModelConfig,
    PipelineConfig,
    WeightRenaming,
    WeightRule,
)
from max.pipelines.lib.config.model_config import (
    _select_dtype_cast,
    _select_quantization_encoding,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from transformers import PreTrainedConfig

# Maps from Safetensor to MAX weight names for Qwen3-MoE.
# Individual expert weights pass through with name mapping only; no stacking.
# Legacy Linear/MLP use ".weight" directly (no ".linear"); MoEGate's router is
# gate_score (a Linear), so HF's mlp.gate.weight -> mlp.gate.gate_score.weight.
# FP8: some checkpoints use weight_scale_inv; parser expects weight_scale.
QWEN3_MOE_SAFETENSOR_MAPPING = {
    "model.": "",  # Removes the "model" prefix.
    "mlp.gate.weight": "mlp.gate.gate_score.weight",  # Router gate
}


def qwen3_moe_weight_rules(
    huggingface_config: PreTrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules a pipeline artifact loads a Qwen3-MoE checkpoint by.

    They make the renames of :func:`convert_qwen3_moe_state_dict`. The rules
    copy no data, so they leave out its float32 cast of FP8 scales: they
    serve checkpoints that store no scales.

    Args:
        huggingface_config: The checkpoint's config. A quantized checkpoint
            is refused, since its scales would need that cast.

    Raises:
        ValueError: If the checkpoint declares a ``quantization_config``.
    """
    if getattr(huggingface_config, "quantization_config", None) is not None:
        raise ValueError(
            "Qwen3-MoE's artifact weight rules load unquantized checkpoints"
            " only: they cannot cast FP8 scales to float32"
        )
    return (
        WeightRenaming(r"^model\.", ""),
        WeightRenaming(r"\.mlp\.gate\.weight$", ".mlp.gate.gate_score.weight"),
    )


def convert_qwen3_moe_state_dict(
    state_dict: dict[str, Weights],
    huggingface_config: PreTrainedConfig,
    pipeline_config: PipelineConfig,
    **unused_kwargs,
) -> dict[str, WeightData]:
    """Converts a Qwen3-MoE checkpoint, renaming its router gate.

    The modules declare every weight in the dtype and shape the checkpoint
    stores it.
    """
    del huggingface_config, pipeline_config
    new_state_dict: dict[str, WeightData] = {}
    for safetensor_name, value in state_dict.items():
        max_name = safetensor_name
        for before, after in QWEN3_MOE_SAFETENSOR_MAPPING.items():
            max_name = max_name.replace(before, after)
        weight_data = value.data()
        # FP8 kernels expect the block's inverse scales in float32.
        if (
            ("weight_scale" in max_name or "input_scale" in max_name)
            and weight_data.dtype.is_float()
            and weight_data.dtype != DType.float32
        ):
            weight_data = weight_data.astype(DType.float32)
        new_state_dict[max_name] = weight_data
    return new_state_dict


# Qwen3 checkpoints follow the Llama 3 safetensors layout. The fallback
# encoding is the one this adapter applied when it lived beside that model; it
# is deliberately not Qwen3Config.DEFAULT_ENCODING, which selects the weights
# MAX serves rather than how a checkpoint is read.
_SAFETENSOR_DEFAULT_ENCODING: SupportedEncoding = "q4_k"

# Maps from Safetensor to MAX weight names.
QWEN3_SAFETENSOR_MAPPING = {
    "model.": "",  # Removes the "model" prefix.
    "g_idx": "perm_idx",  # Specific to Llama GPT-Q weights.
}


def _convert_safetensor_with_model_config(
    state_dict: dict[str, Weights],
    huggingface_config: PreTrainedConfig,
    model_config: MAXModelConfig,
) -> dict[str, WeightData]:
    """Helper function to convert safetensor state dict using a specific model config.

    This allows the same conversion logic to be used for both target and draft models.
    """
    # TODO(MXF-517): this should be resolved by the ArchConfig, not the adapter.
    resolved_encoding = _select_quantization_encoding(
        model_config, _SAFETENSOR_DEFAULT_ENCODING
    )
    cast_from, cast_to = _select_dtype_cast(
        model_config, _SAFETENSOR_DEFAULT_ENCODING
    )
    new_state_dict: dict[str, WeightData] = {}
    # Map the weight names.
    for safetensor_name, value in state_dict.items():
        max_name = safetensor_name
        for before, after in QWEN3_SAFETENSOR_MAPPING.items():
            max_name = max_name.replace(before, after)
        new_state_dict[max_name] = value.data()
    if resolved_encoding == "gptq":
        # hack: argsort the perm_idx array
        for key, weight_data in new_state_dict.items():
            np_array = np.from_dlpack(weight_data.data)
            if key.endswith("perm_idx"):
                new_state_dict[key] = WeightData.from_numpy(
                    np.argsort(np_array).astype(np.int32), key
                )
    if resolved_encoding == "gptq":
        for key, weight_data in new_state_dict.items():
            # TODO(E2EOPT-243): gptq models actually have a dtype of float16
            # not bfloat16. Sadly, MMA does not support float16 currently, so
            # we must use bfloat16 for now.
            # That said, leave scale and bias in float16 (apparently that is
            # needed for correctness). The rest must be converted to bfloat16.
            if weight_data.dtype == DType.float16 and not (
                key.endswith(("bias", "scales"))
            ):
                new_state_dict[key] = weight_data.astype(DType.bfloat16)

    if cast_from:
        assert cast_to, (
            "Invalid configuration: cast_to is not set but cast_from is set. "
            "This should not happen."
        )
        for key, weight_data in new_state_dict.items():
            if weight_data.dtype == supported_encoding_dtype(cast_from):
                new_state_dict[key] = weight_data.astype(
                    supported_encoding_dtype(cast_to)
                )

    # The GPTQ algorithm only use a subset of its keys based on the specific
    # configuration, while the unused keys remain present in the state dict
    # but are filled with dummy values for compatibility reasons. We have
    # `strict=True`, so we need to remove those unused keys when we're running
    # a GPTQ Llama model.
    if hasattr(huggingface_config, "quantization_config"):
        UNUSED_KEYS = [".bias", ".qzeros"]
        if huggingface_config.quantization_config.get("desc_act") is True:
            UNUSED_KEYS.extend(["v_proj.perm_idx", "k_proj.perm_idx"])
        else:
            UNUSED_KEYS.append("perm_idx")
        keys_to_remove = [
            key
            for key in new_state_dict
            if any(key.endswith(suffix) for suffix in UNUSED_KEYS)
        ]
        for key in keys_to_remove:
            new_state_dict.pop(key, None)

    return new_state_dict


def convert_safetensor_state_dict(
    state_dict: dict[str, Weights],
    huggingface_config: PreTrainedConfig,
    pipeline_config: PipelineConfig,
    model_config: MAXModelConfig | None = None,
    **unused_kwargs,
) -> dict[str, WeightData]:
    """Converts a Qwen3 checkpoint, a draft's under its own model config."""
    return _convert_safetensor_with_model_config(
        state_dict, huggingface_config, model_config or pipeline_config.model
    )


# Maps from GGUF to MAX weight names.
