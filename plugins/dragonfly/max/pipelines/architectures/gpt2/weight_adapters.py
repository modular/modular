# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Weight adapter mapping HuggingFace GPT-2 safetensors to the MAX graph.

HuggingFace ``GPT2LMHeadModel`` names parameters under a ``transformer.``
prefix with per-block ``h.<i>``. The attention/MLP projections are ``Conv1D``
layers whose weights are stored ``[in, out]``; MAX ``Linear`` expects
``[out, in]``, so those four matrices are transposed. ``lm_head`` is tied to
``wte`` and is not stored separately, so it is synthesized as a copy. The
registered causal-mask buffers (``attn.bias`` / ``attn.masked_bias``) are
dropped — they are not parameters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from max.dtype import DType
from max.graph.weights import WeightData, Weights
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.modeling.config_enums import supported_encoding_dtype

from .model_config import GPT2Config

# Conv1D matrices stored [in, out] by HuggingFace; transpose to [out, in].
_TRANSPOSE_SUFFIXES = (
    ".c_attn.weight",
    ".c_proj.weight",
    ".c_fc.weight",
)

# Registered buffers that are not parameters.
_DROP_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def _max_name(hf_name: str) -> str:
    name = hf_name.removeprefix("transformer.")
    if name.startswith("h."):
        name = "layers." + name[len("h.") :]
    return name


def convert_safetensor_state_dict(
    state_dict: dict[str, Weights],
    *,
    pipeline_config: Any = None,
    **unused_kwargs,
) -> dict[str, WeightData]:
    new_state_dict: dict[str, WeightData] = {}
    wte_key = None
    for hf_name, value in state_dict.items():
        if any(hf_name.endswith(s) for s in _DROP_SUFFIXES):
            continue
        max_name = _max_name(hf_name)
        if any(hf_name.endswith(s) for s in _TRANSPOSE_SUFFIXES):
            arr = np.from_dlpack(value.data())
            new_state_dict[max_name] = WeightData.from_numpy(
                np.ascontiguousarray(arr.T), max_name
            )
        else:
            new_state_dict[max_name] = value.data()
        if max_name == "wte.weight":
            wte_key = max_name

    # lm_head is weight-tied to the token embedding; synthesize when absent.
    if "lm_head.weight" not in new_state_dict and wte_key is not None:
        wte = np.from_dlpack(new_state_dict[wte_key])
        new_state_dict["lm_head.weight"] = WeightData.from_numpy(
            np.ascontiguousarray(wte), "lm_head.weight"
        )

    # GPT-2 ships float32; the graph runs in the requested fp16/bf16 encoding.
    # Cast every weight to the target dtype so it matches the graph's weights.
    target_dtype: DType | None = None
    if pipeline_config is not None:
        # TODO(MXF-517): this should be resolved by the ArchConfig, not the adapter.
        encoding = _select_quantization_encoding(
            pipeline_config.model, GPT2Config.DEFAULT_ENCODING
        )
        target_dtype = supported_encoding_dtype(encoding)
    if target_dtype is not None:
        for key, weight_data in new_state_dict.items():
            if weight_data.dtype != target_dtype:
                new_state_dict[key] = weight_data.astype(target_dtype)

    return new_state_dict
