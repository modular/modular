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

"""Synthetic pixel generation dataset, built in memory."""

from __future__ import annotations

import tempfile
from pathlib import Path

from max.benchmark.benchmark_shared.tasks import (
    IMAGE_INPUT_TASKS,
    BenchmarkTask,
)
from PIL import Image

from ..video_schema import get_video_request_schema
from .pixel import build_image_options, build_request
from .sampling import SampleInputs
from .types import RequestSamples, Samples


def _get_placeholder_image_path(
    *,
    width: int,
    height: int,
) -> str:
    image_path = (
        Path(tempfile.gettempdir())
        / f"max_benchmark_random_image_{width}x{height}.png"
    )
    if not image_path.exists():
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), color="white").save(image_path)
    return str(image_path)


def sample_requests(
    num_requests: int,
    *,
    benchmark_task: BenchmarkTask,
    image_width: int | None = None,
    image_height: int | None = None,
    image_steps: int | None = None,
    image_guidance_scale: float | None = None,
    image_negative_prompt: str | None = None,
    image_seed: int | None = None,
    num_frames: int | None = None,
    video_request_schema: str | None = None,
    video_duration_seconds: int | None = None,
    video_aspect_ratio: str | None = None,
    video_short_edge: int | None = None,
    keyframes: str | None = None,
) -> RequestSamples:
    """Samples synthetic requests with placeholder input images.

    The image, video and keyframe arguments set every request's image
    options.
    """
    image_options = build_image_options(
        image_width=image_width,
        image_height=image_height,
        image_steps=image_steps,
        image_guidance_scale=image_guidance_scale,
        image_negative_prompt=image_negative_prompt,
        image_seed=image_seed,
        num_frames=num_frames,
        video_request_schema=video_request_schema,
        video_duration_seconds=video_duration_seconds,
        video_aspect_ratio=video_aspect_ratio,
        video_short_edge=video_short_edge,
        keyframes=keyframes,
    )
    input_image_paths: list[str] = []
    schema = get_video_request_schema(video_request_schema)
    if schema is not None:
        assert image_options is not None
        input_image_paths = schema.keyframe_paths(image_options)
    # Both image-to-image and image-to-video consume an input image; only
    # the payload routing (num-frames) differs downstream.
    elif benchmark_task in IMAGE_INPUT_TASKS:
        input_image_paths = [
            _get_placeholder_image_path(
                width=image_width or 1024,
                height=image_height or 1024,
            )
        ]

    requests = [
        build_request(
            prompt=f"Random prompt {idx} for benchmarking pixel generation pipelines",
            image_options=image_options,
            input_image_paths=input_image_paths,
        )
        for idx in range(num_requests)
    ]
    return RequestSamples(requests=requests)


def sample(inputs: SampleInputs) -> Samples:
    """Samples synthetic pixel-generation requests."""
    config = inputs.config
    return sample_requests(
        num_requests=inputs.num_prompts,
        benchmark_task=inputs.benchmark_task,
        image_width=config.image_width,
        image_height=config.image_height,
        image_steps=config.image_steps,
        image_guidance_scale=config.image_guidance_scale,
        image_negative_prompt=config.image_negative_prompt,
        image_seed=config.image_seed,
        num_frames=config.num_frames,
        video_request_schema=config.video_request_schema,
        video_duration_seconds=config.video_duration_seconds,
        video_aspect_ratio=config.video_aspect_ratio,
        video_short_edge=config.video_short_edge,
        keyframes=config.keyframes,
    )
