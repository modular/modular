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
"""The registered DeepSeek-V4 decoder, served by role from an artifact."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import ClassVar

from max import tree
from max.graph.weights import WeightData
from max.pipelines.lib import MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.output_tail import LogitRowsArg, TailOutputs
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh
from transformers import PreTrainedConfig
from typing_extensions import Self

from .deepseekV4 import DeepseekV4
from .model import set_checkpoint_dtypes
from .model_config import DeepseekV4Config

__all__ = [
    "RegisteredDeepseekV4Config",
    "RegisteredDeepseekV4Decoder",
]


@dataclass(kw_only=True)
class RegisteredDeepseekV4Config(DeepseekV4Config):
    """The config the registered decoder completes from the checkpoint."""

    pipeline_config: PipelineConfig | None = field(default=None, repr=False)

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Retains the pipeline config, which says whether rules loaded."""
        config = DeepseekV4Config.initialize(
            pipeline_config, model_config, max_seq_len=max_seq_len
        )
        return cls(
            **{
                item.name: getattr(config, item.name)
                for item in fields(config)
                if item.name != "raw_checkpoint_weights"
            },
            # Only an artifact export loads the raw weight rules
            # (``weight_rules_for_artifacts_only``).
            raw_checkpoint_weights=pipeline_config.artifact_export,
            pipeline_config=pipeline_config,
        )

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Sets what the config reads off the loaded checkpoint."""
        config = DeepseekV4Config.finalize(
            self, huggingface_config, state_dict, outputs
        )
        set_checkpoint_dtypes(
            config,
            huggingface_config,
            norm_dtype=state_dict["norm.weight"].dtype,
            embed_dtype=state_dict["embed.weight"].dtype,
        )
        return config


class RegisteredDeepseekV4Decoder(DeepseekV4):
    """Accepts the shared role tree in place of the positional call."""

    graph_name: ClassVar[str] = "DeepseekV4Model"
    input_layout: ClassVar[tuple[str, ...]] = (
        "tokens",
        "return_n_logits",
        "logit_rows",
        "input_row_offsets",
        "kv",
    )

    def __init__(self, config: RegisteredDeepseekV4Config) -> None:
        devices = tuple(ref.to_device() for ref in config.devices)
        super().__init__(
            config,
            config.kv_params,
            DeviceMesh(devices, (len(devices),), ("tp",)),
        )

    def forward(
        self,
        tokens: Tensor | RowDecoderInputs,
        logit_rows: LogitRowsArg | None = None,
        input_row_offsets: Tensor | None = None,
        *rest: Tensor,
    ) -> TailOutputs:
        """Rebuilds the trunk's positional call from the role fields."""
        if isinstance(tokens, Tensor):
            assert logit_rows is not None
            assert input_row_offsets is not None
            return super().forward(tokens, logit_rows, input_row_offsets, *rest)
        inputs = tokens
        return super().forward(
            inputs.tokens,
            inputs.logit_rows,
            inputs.input_row_offsets,
            *tree.leaves(inputs.kv),
        )
