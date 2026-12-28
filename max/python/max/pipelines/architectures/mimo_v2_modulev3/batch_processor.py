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
"""Batching for the registered MiMo-V2 decoder and its vision tower.

A serving engine prepares MiMo's media itself, through the preprocessing
graphs the artifact records. MAX Serve's tokenizer for MiMo takes text only,
so its batches carry no images and the decoder takes empty embeddings.
"""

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

from .model_config import MiMoV2Config


class MiMoV2BatchProcessor(DecoderBatchProcessor):
    """Batches ragged text; a MAX Serve batch has no images to encode."""

    _empty_embeddings: list[Buffer] | None = None

    @property
    def _config(self) -> MiMoV2Config:
        assert isinstance(self.config, MiMoV2Config)
        return self.config

    def bind_vision_encoder(
        self,
        *,
        vision_model: CompiledCallable[Any, Any],
        session: InferenceSession,
    ) -> None:
        """Takes the vision graph, which MAX Serve never runs for MiMo."""

    def pack_vision_inputs(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
    ) -> list[Buffer] | None:
        """Returns ``None``: the text tokenizer selects no images.

        Raises:
            NotImplementedError: If a batch selects an image.
        """
        if any(images for _, images in selection):
            raise NotImplementedError(
                "MiMo-V2 takes images only through a serving engine that"
                " runs its exported preprocessing graphs"
            )
        return None

    def vision_execute(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
        packed: list[Buffer] | None,
    ) -> VisionEncodeResult:
        """Returns empty embeddings, as no image was packed."""
        assert packed is None
        return VisionEncodeResult(
            embeddings=self.empty_vision_embeddings(devices)
        )

    def empty_vision_embeddings(self, devices: list[Device]) -> list[Buffer]:
        """Per-device zero-row image embeddings, cached for every step."""
        if self._empty_embeddings is None:
            self._empty_embeddings = create_empty_image_embeddings(
                devices, self._config.hidden_size, self._config.dtype
            )
        return self._empty_embeddings
