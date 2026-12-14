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
"""Serves a model on the MAX model worker with the standard server's handling.

A model that does not run on Mach gets the same tokenizer, request handling,
routes and model worker on cascade as on the standard server. Cascade owns the
process and the HTTP server; :func:`max.serve.api_server.configure_app` and
:func:`max.serve.api_server.lifespan` supply everything a request touches.
That covers every task the standard server serves (text, embeddings, vision,
pixel and audio generation) without a cascade pipeline per architecture.
"""

from __future__ import annotations

from collections.abc import AsyncIterable

from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIRequest,
    Modality,
)
from max.experimental.cascade.interfaces.pipeline import GenAIPipeline
from max.pipelines.lib import PipelineArgs
from max.pipelines.modeling.types import PipelineTask
from max.serve.api_server import (
    ServingTokenGeneratorSettings,
    build_serving_settings,
)

_INPUTS: dict[PipelineTask, set[Modality]] = {
    PipelineTask.TEXT_GENERATION: {Modality.TEXT, Modality.IMAGE},
    PipelineTask.EMBEDDINGS_GENERATION: {Modality.TEXT},
    PipelineTask.PIXEL_GENERATION: {Modality.TEXT, Modality.IMAGE},
    PipelineTask.AUDIO_GENERATION: {Modality.TEXT},
}
_OUTPUTS: dict[PipelineTask, set[Modality]] = {
    PipelineTask.TEXT_GENERATION: {Modality.TEXT},
    PipelineTask.EMBEDDINGS_GENERATION: set(),
    PipelineTask.PIXEL_GENERATION: {Modality.IMAGE},
    PipelineTask.AUDIO_GENERATION: set(),
}


class LegacyServePipeline(GenAIPipeline):
    """A model served through the standard server's request handling.

    It has no cascade workers: the model worker is the standard server's,
    which :func:`max.serve.api_server.lifespan` starts. ``serve_deployed``
    serves it on the standard server's routes instead of cascade's.
    """

    def __init__(self, serving_settings: ServingTokenGeneratorSettings) -> None:
        """Wraps the resolved model.

        Args:
            serving_settings: The model, tokenizer and memory plan, as
                :func:`~max.serve.api_server.build_serving_settings`
                resolves them for ``max serve``.
        """
        self.serving_settings = serving_settings
        self.model_name = serving_settings.pipeline_config.models.model_name

    @classmethod
    def from_args(cls, args: PipelineArgs) -> LegacyServePipeline:
        """Resolves *args* the way the standard server does.

        Args:
            args: The arguments ``max serve`` resolved.

        Returns:
            The pipeline for the resolved model.
        """
        return cls(build_serving_settings(args))

    @property
    def task(self) -> PipelineTask:
        """The task the model serves."""
        return self.serving_settings.task

    def supported_input_modalities(self) -> set[Modality]:
        """Accept the inputs the model's task takes."""
        return set(_INPUTS.get(self.task, {Modality.TEXT}))

    def supported_output_modalities(self) -> set[Modality]:
        """Emit the outputs the model's task produces."""
        return set(_OUTPUTS.get(self.task, set()))

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        raise NotImplementedError(
            "LegacyServePipeline answers through the standard server's "
            "routes, not cascade's generate."
        )
