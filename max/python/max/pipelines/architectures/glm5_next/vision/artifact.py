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
"""What a GLM-5.3-Flash pipeline artifact holds beside the vision graph.

A serving engine lays the checkpoint's images and video out by the media
layout, and readies each temporal patch of a clip with the video
preprocessing graph, which does what the tokenizer's video processor does.
Images take :mod:`.preprocess`'s graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from max._artifact.vision import (
    Glm5NextSmartResize,
    ModalityLayout,
    PerFrame,
    PerTemporalPatch,
    PromptText,
    Span,
    TemplateMarkers,
    VideoLayout,
    VisionMetadata,
)
from max.nn.legacy.image_preprocess import video_preprocess_input_types
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.graph_specs import GraphSpec

from .image_processor import (
    Glm5NextImageProcessor,
    Glm5NextPatchifier,
    load_processor_config,
)
from .preprocess_graph import Glm5NextVideoPreprocess
from .video_processor import Glm5NextVideoProcessor

__all__ = [
    "glm5_next_media_layout",
    "glm5_next_vision_metadata",
    "glm5_next_vision_preprocess_video_spec",
]

# The chat template's text around a clip, which the tokenizer keeps.
_VIDEO_START = "<|begin_of_video|>"
_VIDEO_END = "<|end_of_video|>"


def _processor_config(pipeline_config: PipelineConfig) -> dict[str, Any]:
    model = pipeline_config.model
    return load_processor_config(
        model.model_path, model.huggingface_model_revision
    )


def _layout(
    processor: Glm5NextPatchifier,
    max_entry_tokens: int | None,
    huggingface_config: Any,
    video_layout: VideoLayout,
) -> ModalityLayout:
    """Returns one modality's layout under ``processor``'s budget.

    Images and video frames share the image placeholder, and the chat
    template writes the image markers around each run.
    """
    return ModalityLayout(
        patch_size=processor.patch_size,
        merge_size=processor.merge_size,
        strategy=Glm5NextSmartResize(
            temporal_patch_size=processor.temporal_patch_size,
            min_tokens=processor.min_image_tokens,
            max_tokens=processor.max_image_tokens,
            max_entry_tokens=max_entry_tokens or 0,
        ),
        span=Span(int(huggingface_config.image_token_id)),
        template_markers=TemplateMarkers(
            int(huggingface_config.image_start_token_id),
            int(huggingface_config.image_end_token_id),
        ),
        video_layout=video_layout,
    )


def glm5_next_vision_metadata(
    pipeline_config: PipelineConfig,
) -> VisionMetadata:
    """Returns the media layout a pipeline's checkpoint is served with.

    Args:
        pipeline_config: The pipeline whose checkpoint names the processor
            config, and whose batch input tokens cap a temporal patch.
    """
    return glm5_next_media_layout(
        pipeline_config.model.huggingface_config,
        _processor_config(pipeline_config),
        pipeline_config.runtime.max_batch_input_tokens,
    )


def glm5_next_media_layout(
    huggingface_config: Any,
    processor_config: Mapping[str, Any],
    max_entry_tokens: int | None,
) -> VisionMetadata:
    """Returns the media layout a GLM-5.3-Flash checkpoint is served with.

    It is the tokenizer's: the checkpoint's image and video processors, the
    video one capping a temporal patch at ``max_entry_tokens``, and the image
    token ids of its ``config.json``.

    Args:
        huggingface_config: The checkpoint's ``config.json``.
        processor_config: Its ``processor_config.json``.
        max_entry_tokens: The batch's input tokens, which cap the decoder
            tokens of one temporal patch of a clip.
    """
    video = Glm5NextVideoProcessor.from_processor_config(
        processor_config, max_entry_tokens=max_entry_tokens
    )
    return VisionMetadata.from_layouts(
        image=_layout(
            Glm5NextImageProcessor.from_processor_config(processor_config),
            None,
            huggingface_config,
            PerFrame(),
        ),
        video=_layout(
            video,
            video.max_entry_tokens,
            huggingface_config,
            PerTemporalPatch(),
        ),
        # The tokenizer caps neither images nor video by bytes. Its image
        # count cap follows the serving length, so the engine keeps its own.
        max_image_bytes=0,
        max_video_bytes=0,
        # A frame's run is the image placeholder's, so only the clip's own
        # markers tell it from an image's.
        video_clip_markers=TemplateMarkers(
            int(huggingface_config.video_start_token_id),
            int(huggingface_config.video_end_token_id),
        ),
        prompt=PromptText(
            video_clip_open=_VIDEO_START,
            video_clip_close=_VIDEO_END,
            video_label_follows_marker=True,
            # A message without media joins its text parts as the text path
            # does.
            text_only_part_separator="\n",
        ),
    )


def glm5_next_vision_preprocess_video_spec(
    pipeline_config: PipelineConfig,
) -> GraphSpec:
    """Returns the graph that preprocesses one temporal patch of a clip.

    The tower encodes each temporal patch in its own pass, so a temporal
    patch is a clip's attention segment. The graph takes the patch's frames
    and two sizes, the clip's content size and canvas.

    Args:
        pipeline_config: The pipeline whose checkpoint names the processor
            config.
    """
    processor = Glm5NextVideoProcessor.from_processor_config(
        _processor_config(pipeline_config)
    )
    return GraphSpec(
        Glm5NextVideoPreprocess(processor),
        "glm5_next_vision_preprocess_video",
        video_preprocess_input_types(processor.temporal_patch_size, 2),
        weights={},
    )
