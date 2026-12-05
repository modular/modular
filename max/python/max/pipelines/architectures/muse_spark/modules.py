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
"""Registered Muse Spark text and vision computations."""

from __future__ import annotations

from collections import OrderedDict

from max import tree
from max._artifact.vision import VisionMetadata
from max.nn import Module
from max.nn.legacy.image_preprocess import image_preprocess_input_types
from max.pipelines.architectures.muse_glimmer.modules import (
    image_processor,
    muse_glimmer_vision_metadata,
    vision_image_ids,
)
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.graph_specs import GraphSpec
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs
from max.tensor import Tensor, default_dtype

from .model_config import MuseSparkConfig
from .muse_spark import MuseSpark, compute_dtype
from .preprocess_graph import MuseSparkImagePreprocess
from .vision import MuseSparkVisionModel, vision_input_tree


class MuseSparkDecoder(Module[[DecoderInputs[Tensor]], DecoderOutputs]):
    """Runs Spark's text tower on the registered KV and image trees."""

    graph_name = "MuseSpark"
    consumes_vision = True
    input_layout = (
        "tokens",
        "return_n_logits",
        "input_row_offsets",
        "vision",
        "kv",
        "ep",
    )

    def __init__(self, config: MuseSparkConfig) -> None:
        super().__init__()
        assert config.mesh is not None
        with default_dtype(compute_dtype(config)):
            self.model = MuseSpark(config, config.mesh, config.ep)
        self.model.name_transparent = True

    def forward(self, inputs: DecoderInputs[Tensor]) -> DecoderOutputs:
        """Runs the text computation, scattering the batch's image rows."""
        assert inputs.vision is not None
        outputs = self.model(
            inputs.tokens,
            inputs.return_n_logits,
            inputs.input_row_offsets,
            inputs.vision.embeddings,
            inputs.vision.scatter_indices,
            *tree.leaves(inputs.kv),
            ep=inputs.ep,
        )
        return DecoderOutputs(
            next_token_logits=outputs[0],
            logits=outputs[1] if len(outputs) == 3 else None,
            logit_offsets=outputs[2] if len(outputs) == 3 else None,
        )


class MuseSparkVision(MuseSparkVisionModel):
    """Muse Glimmer's vision tower, built from Spark's config."""

    graph_name = "MuseSparkVisionModel"

    def __init__(self, config: MuseSparkConfig) -> None:
        dtype = compute_dtype(config)
        with default_dtype(dtype):
            super().__init__(
                config.vision_config,
                config.text_config.hidden_size,
                config.text_config.rms_norm_eps,
            )
        self.config = config
        self.embedding_dtype = dtype
        self.embedding_dim = config.text_config.hidden_size

    def input_types(self) -> OrderedDict[str, object]:
        """Groups the tower's inputs as a serving engine packs them."""
        return vision_input_tree(
            self.config.vision_config,
            self.config.devices[0],
            self.embedding_dtype,
        )

    @classmethod
    def vision_metadata(
        cls, pipeline_config: PipelineConfig, config: MuseSparkConfig
    ) -> VisionMetadata:
        """Returns the image layout the tokenizer sizes and splices images by."""
        return muse_glimmer_vision_metadata(
            image_processor(pipeline_config),
            config.image_token_id,
            *vision_image_ids(pipeline_config.model),
        )

    @classmethod
    def vision_preprocess_spec(
        cls, pipeline_config: PipelineConfig, config: MuseSparkConfig
    ) -> GraphSpec:
        """Returns the graph that preprocesses one image for the tower."""
        return GraphSpec(
            MuseSparkImagePreprocess(
                image_processor(pipeline_config),
                config.vision_config,
                compute_dtype(config),
            ),
            "muse_spark_vision_preprocess",
            image_preprocess_input_types(),
            weights={},
        )
