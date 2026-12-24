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
"""The Qwen3 decoders the architecture registers for ``DECODER``."""

from __future__ import annotations

from max import tree
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import (
    PagedCacheValues,
    kv_input_values,
)
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor, default_dtype

from .model_config import Qwen3Config
from .qwen3 import Qwen3TextModel, replicate


class _Qwen3Decoder(Module[[RowDecoderInputs[Tensor]], TailOutputs]):
    """The Qwen3 model, bound to the registered decoder's inputs."""

    graph_name = "qwen3"
    """The name the graph compiled under before registration, which keys
    precompiled MEFs."""

    # The graph keeps the ModuleV3 text decoders' input order.
    input_layout = (
        "tokens",
        "input_row_offsets",
        "logit_rows",
        "signals",
        "kv",
    )
    """The graph's inputs in order: the batch, the allreduce signal buffers,
    then the KV cache."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.kv_params = config.kv_params
        # Block-scaled checkpoints keep their embedding and router in
        # bfloat16; only the projections they quantize carry FP8.
        storage = (
            DType.bfloat16 if config.quant_config is not None else config.dtype
        )
        with default_dtype(storage):
            self.model = Qwen3TextModel(config)
        # The checkpoint names the weights from its root, so the model adds
        # no path segment of its own.
        self.model.name_transparent = True

    def forward(self, inputs: RowDecoderInputs[Tensor]) -> TailOutputs:
        """Runs the decoder over the batch."""
        mesh = self.model.norm.weight.mesh
        tokens = replicate(inputs.tokens, mesh)
        kv_collection = PagedCacheValues.from_upstream(
            tree.leaves(
                self.kv_params.unflatten_kv_inputs(
                    iter(kv_input_values(tree.leaves(inputs.kv)))
                ),
                leaf=KVCacheInputsPerDevice,
            ),
            tokens.mapping,
        )
        return self.model(
            tokens,
            replicate(inputs.input_row_offsets, mesh),
            inputs.logit_rows,
            kv_collection,
        )


class Qwen3Decoder(_Qwen3Decoder):
    """Dense Qwen3, registered for the ``DECODER`` role."""


class Qwen3MoeDecoder(_Qwen3Decoder):
    """Qwen3-MoE, registered for the ``DECODER`` role.

    Its layers route through the checkpoint's stacked experts, tensor-parallel
    over the mesh's ``tp`` axis, and its dense layers use the same attention.
    """
