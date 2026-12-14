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
"""Input batching and image encoding for Mistral Large 4."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from max.driver import Buffer, Device
from max.engine import InferenceSession
from max.pipelines.context import ImageMetadata, TextAndVisionContext
from max.pipelines.lib.module_registration import DecoderBatchProcessor
from max.pipelines.lib.vision_batching import create_empty_image_embeddings
from max.pipelines.lib.vision_encoder_cache import VisionEncodeResult
from max.tensor.compilation import CompiledCallable

from .config import MistralLarge4Config
from .vision import MistralLarge4VisionConfig
from .vision_inputs import pack_images


class MistralLarge4BatchProcessor(DecoderBatchProcessor):
    """Batches the shared decoder inputs and encodes the selected images.

    The tower runs on the first device, and every device takes a copy of its
    rows, which the decoder declares replicated on its mesh.
    """

    _vision_model: CompiledCallable[Any, Any] | None = None
    _empty_embeddings: list[Buffer] | None = None

    @property
    def _vision_config(self) -> MistralLarge4VisionConfig:
        config = self.config
        assert isinstance(config, MistralLarge4Config)
        assert config.vision is not None
        return config.vision

    def bind_vision_encoder(
        self,
        *,
        vision_model: CompiledCallable[Any, Any],
        session: InferenceSession,
    ) -> None:
        """Binds the compiled vision graph."""
        del session
        self._vision_model = vision_model

    def pack_vision_inputs(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
    ) -> list[Buffer]:
        """Packs the images the vision encoder cache selected, on device 0."""
        return pack_images(
            [image for _, images in selection for image in images],
            self._vision_config,
            devices[0],
        )

    def vision_execute(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
        packed: list[Buffer] | None,
    ) -> VisionEncodeResult:
        """Encodes the packed images into one row per placeholder."""
        if packed is None:
            packed = self.pack_vision_inputs(selection, devices)
        assert self._vision_model is not None, (
            "the vision graph was not bound before encoding images"
        )
        output = self._vision_model.execute_raw(*packed)[0]
        return VisionEncodeResult(
            embeddings=[output.to(device) for device in devices]
        )

    def empty_vision_embeddings(self, devices: list[Device]) -> list[Buffer]:
        """Per-device zero-row embeddings, for batches with no new image.

        Every text-only and decode step asks for the pipeline's own devices,
        so those are built once.
        """
        config = self._vision_config
        if devices != self.runtime.devices:
            return create_empty_image_embeddings(
                devices, config.hidden_size, config.dtype
            )
        if self._empty_embeddings is None:
            self._empty_embeddings = create_empty_image_embeddings(
                devices, config.hidden_size, config.dtype
            )
        return self._empty_embeddings
