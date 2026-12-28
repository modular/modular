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
"""Registered GLM-5.3-Flash decoder."""

from __future__ import annotations

from typing import ClassVar

from max import tree
from max.dtype import DType
from max.nn import Module
from max.pipelines.lib.module_registration import decoder_vision_input_types
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.role_contracts import (
    RowDecoderInputs,
    VisionInputs,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMesh, TensorLayout

from .glm5_next import Glm5Next
from .model_config import Glm5NextConfig


class Glm5NextDecoder(
    Module[[RowDecoderInputs[Tensor]], TailOutputs | tuple[Tensor, ...]]
):
    """Binds GLM's existing sparse-MLA and KDA computation to registered inputs.

    It runs tensor-parallel attention over a ``tp`` mesh, or one attention
    replica per device over a ``dp`` mesh, with its experts expert-parallel.
    It merges the batch's image rows into the token embeddings when the
    checkpoint ships a vision tower. Built as one pipeline stage, it holds
    only that stage's layers and hands the next stage its residual streams.
    """

    graph_name = "Glm5Next"
    consumes_vision: ClassVar[bool] = True
    supports_data_parallel: ClassVar[bool] = True
    supports_pipeline_stages: ClassVar[bool] = True

    def __init__(self, config: Glm5NextConfig) -> None:
        super().__init__()
        dtype = (
            DType.bfloat16 if config.quant_config is not None else config.dtype
        )
        with default_dtype(dtype):
            self.model = Glm5Next(config, config.kv_params, config.ep_config)
        self.model.name_transparent = True

    @classmethod
    def vision_input_types(
        cls, config: Glm5NextConfig, mesh: DeviceMesh
    ) -> VisionInputs[TensorLayout] | None:
        """Declares the image inputs of a checkpoint with a vision tower.

        Only the first pipeline stage embeds tokens and merges image rows,
        but every stage declares the same inputs and the others ignore
        them, so the stages share one input layout. A text-only checkpoint
        declares none.
        """
        if config.vision_config is None:
            return None
        return decoder_vision_input_types(
            mesh, config.vision_config.dtype, config.hidden_size
        )

    def forward(
        self, inputs: RowDecoderInputs[Tensor]
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Runs the decoder with its KV state and optional expert exchange.

        A pipeline stage before the last returns its residual streams, which
        the next stage takes as its stage boundary.
        """
        assert inputs.batch_context_lengths is not None
        return self.model(
            inputs.tokens,
            inputs.logit_rows,
            inputs.input_row_offsets,
            inputs.batch_context_lengths[0],
            *tree.leaves(inputs.kv),
            vision=inputs.vision,
            ep=inputs.ep,
            host_input_row_offsets=inputs.host_input_row_offsets,
            data_parallel_splits=inputs.data_parallel_splits,
            boundary=(
                None
                if inputs.stage_boundary is None
                else list(inputs.stage_boundary)
            ),
        )
