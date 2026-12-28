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
"""The GLM-5.x decoder, registered for the ``DECODER`` role."""

from __future__ import annotations

from typing import ClassVar

from max import functional as F
from max import tree
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.outputs import LogitRows
from max.pipelines.lib.data_parallel import (
    replica_context_lengths,
    replica_mapping,
)
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.role_contracts import (
    BroadcastsVerifyRange,
    RowDecoderInputs,
)
from max.tensor import Tensor, default_dtype

from .model_config import Glm5_1Config
from .text_model import Glm5_1TextModel, hisparse_inputs_from_values


class Glm5_1Decoder(
    Module[[RowDecoderInputs], TailOutputs | tuple[Tensor, ...]],
    BroadcastsVerifyRange,
):
    """GLM-5.x's sparse-MLA decoder, shared with DeepSeek-V3.2.

    It runs tensor-parallel attention over a ``tp`` mesh, one attention
    replica per device over a ``dp`` mesh, or, under expert parallelism,
    tensor-parallel replicas over a ``(dp, tp)`` mesh, with its experts
    tensor-parallel or, under expert parallelism, spread across the devices.
    """

    graph_name: ClassVar[str] = "DeepseekV3_2"
    supports_data_parallel: ClassVar[bool] = True
    supports_multi_device_replicas: ClassVar[bool] = True
    supports_pipeline_stages: ClassVar[bool] = True

    def __init__(self, config: Glm5_1Config) -> None:
        super().__init__()
        if config.mesh is None:
            raise ValueError("GLM-5.x needs a mesh: apply the runtime first")
        self.ep_config = config.ep_config
        # Quantized checkpoints keep norms, biases and embeddings in bf16.
        dtype = (
            DType.bfloat16 if config.quant_config is not None else config.dtype
        )
        with default_dtype(dtype):
            self.language_model = Glm5_1TextModel(config, config.ep_config)
        self.config = config
        self.kv_params = config.kv_params

    def forward(
        self, inputs: RowDecoderInputs
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Runs the decoder over the batch.

        A pipeline stage before the last returns each device's hidden
        states, which the next stage takes as its stage boundary.
        """
        mesh = self.config.mesh
        assert mesh is not None
        assert inputs.batch_context_lengths is not None

        data_parallel_splits: Tensor | None = None
        input_row_offsets_i64: Tensor | None = None
        dp_degree = self.config.data_parallel_degree
        if dp_degree > 1:
            # Only the fused target builds each replica's verify frames.
            if self.config.logit_row_kind is LogitRows.VERIFY:
                raise ValueError(
                    "data-parallel GLM5.1 serves no verify-row deployment "
                    "through its registered decoder"
                )
            assert inputs.host_input_row_offsets is not None
            batch_context_length = replica_context_lengths(
                inputs.batch_context_lengths, mesh
            )
            data_parallel_splits = inputs.data_parallel_splits
            input_row_offsets_i64 = F.cast(
                inputs.host_input_row_offsets, DType.int64
            )
        else:
            batch_context_length = inputs.batch_context_lengths[0]

        kv_inputs = iter(kv_input_values(inputs.kv))
        # A ``MultiKVCacheParams`` tree unflattens to a dict keyed by child
        # name, so the two caches are addressed by name rather than position.
        kv_tree = self.kv_params.unflatten_kv_inputs(kv_inputs)
        assert isinstance(kv_tree, dict)
        # Replicas serve different requests, so their caches vary;
        # tensor-parallel devices all store the same latent cache.
        kv_mapping = replica_mapping(mesh)

        def collection(name: str) -> PagedCacheValues:
            leaves = tree.leaves(kv_tree[name], leaf=KVCacheInputsPerDevice)
            return PagedCacheValues.from_upstream(leaves, kv_mapping)

        hisparse = hisparse_inputs_from_values(
            self.config,
            [x._graph_value for x in tree.leaves(inputs.hisparse or ())],
        )
        outputs = self.language_model(
            inputs.tokens,
            collection("mla"),
            collection("indexer"),
            inputs.logit_rows,
            inputs.input_row_offsets,
            batch_context_length,
            data_parallel_splits,
            input_row_offsets_i64,
            inputs.ep,
            hisparse,
            boundary=(
                None
                if inputs.stage_boundary is None
                else list(inputs.stage_boundary)
            ),
        )
        return outputs
