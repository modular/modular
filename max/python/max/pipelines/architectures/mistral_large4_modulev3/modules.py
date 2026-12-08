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
"""Mistral Large 4's registered decoder and vision tower."""

from __future__ import annotations

from max.dtype import DType
from max.graph import TensorType
from max.nn import Module
from max.nn.common_layers.kv_cache import kv_input_values
from max.pipelines.lib.module_registration import decoder_vision_input_types
from max.pipelines.lib.role_contracts import (
    DecoderInputs,
    DecoderOutputs,
    VisionInputs,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMesh, TensorLayout

from .config import MistralLarge4Config
from .mistral_large4 import MistralLarge4
from .vision import MistralLarge4Vision, vision_input_types

__all__ = ["MistralLarge4Decoder", "MistralLarge4VisionTower"]


class MistralLarge4Decoder(Module[[DecoderInputs[Tensor]], DecoderOutputs]):
    """Runs the language model on the registered decoder inputs.

    The graph keeps its name and its input order: the batch, the host
    context length, the KV cache's leaves, the expert-parallel buffers,
    then the image rows.
    """

    graph_name = "MistralLarge4"
    consumes_vision = True
    input_layout = (
        "tokens",
        "return_n_logits",
        "input_row_offsets",
        "batch_context_lengths",
        "kv",
        "ep",
        "vision",
    )

    def __init__(self, config: MistralLarge4Config) -> None:
        super().__init__()
        # The checkpoint stores its unquantized tensors in bfloat16, whatever
        # the encoding names.
        with default_dtype(DType.bfloat16):
            self.model = MistralLarge4(
                config, config.kv_params, config.ep_config
            )
        self.model.name_transparent = True
        language_model = self.model.language_model
        language_model.return_logits = config.return_logits
        language_model.return_hidden_states = config.return_hidden_states
        language_model.emit_last_token_logits = config.emit_last_token_logits

    @classmethod
    def vision_input_types(
        cls, config: MistralLarge4Config, mesh: DeviceMesh
    ) -> VisionInputs[TensorLayout] | None:
        """Declares the image rows, when the vision graph is built."""
        if not config.encodes_images:
            return None
        assert config.vision is not None
        return decoder_vision_input_types(
            mesh, config.vision.dtype, config.hidden_size
        )

    def forward(self, inputs: DecoderInputs[Tensor]) -> DecoderOutputs:
        """Runs one step, merging the batch's image rows when declared."""
        assert inputs.batch_context_lengths is not None
        kv_tree = self.model.kv_params.unflatten_kv_inputs(
            iter(kv_input_values(inputs.kv))
        )
        assert isinstance(kv_tree, dict)
        vision = inputs.vision
        return self.model(
            inputs.tokens,
            inputs.return_n_logits,
            inputs.input_row_offsets,
            inputs.batch_context_lengths[0],
            kv_tree,
            inputs.ep,
            None if vision is None else vision.embeddings,
            None if vision is None else vision.scatter_indices,
        )


class MistralLarge4VisionTower(MistralLarge4Vision):
    """The vision tower and projector, on the first device.

    It runs once per batch of new images, whatever the decoder's mesh is,
    and the pipeline's vision cache copies its rows to every device.
    """

    graph_name = "MistralLarge4Vision"

    def __init__(self, config: MistralLarge4Config) -> None:
        assert config.vision is not None
        with default_dtype(config.vision.dtype):
            super().__init__(config.vision)
        self.vision_config = config.vision
        self.device_ref = config.devices[0]
        self.embedding_dtype = config.vision.dtype
        self.embedding_dim = config.hidden_size

    @staticmethod
    def is_enabled(config: MistralLarge4Config) -> bool:
        """Returns whether the decoder merges image rows."""
        return config.encodes_images

    def input_types(self) -> tuple[TensorType, ...]:
        """Returns the packed patches, their positions and the merge plan."""
        return tuple(vision_input_types(self.vision_config, self.device_ref))
