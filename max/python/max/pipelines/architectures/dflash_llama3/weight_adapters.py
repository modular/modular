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
"""Maps the DFlash draft checkpoint's names onto the MAX tree."""

from __future__ import annotations

from max.graph.weights import WeightData, Weights
from max.pipelines.lib import MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import _select_dtype_cast
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from transformers import AutoConfig

from .model_config import DFlashLlama3TransformerConfig


def convert_safetensor_state_dict(
    state_dict: dict[str, Weights],
    huggingface_config: AutoConfig,
    pipeline_config: PipelineConfig,
    model_config: MAXModelConfig | None = None,
    **unused_kwargs,
) -> dict[str, WeightData]:
    """Converts the draft checkpoint under its own model config."""
    del huggingface_config
    cast_from, cast_to = _select_dtype_cast(
        model_config or pipeline_config.model,
        DFlashLlama3TransformerConfig.DEFAULT_ENCODING,
    )
    new_state_dict: dict[str, WeightData] = {}
    for safetensor_name, value in state_dict.items():
        new_state_dict[safetensor_name.replace("model.", "")] = value.data()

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

    return new_state_dict
