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

"""Base class for pixel generation datasets."""

from __future__ import annotations

import dataclasses

from .local import LocalBenchmarkDataset
from .sampling import SampleInputs
from .types import (
    PixelGenerationImageOptions,
    PixelGenerationSampledRequest,
    Samples,
)


class PixelBenchmarkDataset(LocalBenchmarkDataset):
    """Base class for pixel generation benchmark datasets."""

    def _build_image_options(
        self,
        *,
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
    ) -> PixelGenerationImageOptions | None:
        options = PixelGenerationImageOptions(
            width=image_width,
            height=image_height,
            steps=image_steps,
            guidance_scale=image_guidance_scale,
            negative_prompt=image_negative_prompt,
            seed=image_seed,
            num_frames=num_frames,
            # ``default`` is the body every backend already sends, so it stays
            # unset here and leaves the option object None when nothing else is
            # set (the payload builders treat None as the default body).
            request_schema=(
                None
                if video_request_schema in (None, "default")
                else video_request_schema
            ),
            duration_seconds=video_duration_seconds,
            aspect_ratio=video_aspect_ratio,
            short_edge=video_short_edge,
            keyframes=keyframes,
        )
        if all(value is None for value in dataclasses.asdict(options).values()):
            return None
        return options

    def _build_request(
        self,
        prompt: str,
        image_options: PixelGenerationImageOptions | None,
        input_image_paths: list[str] | None = None,
    ) -> PixelGenerationSampledRequest:
        return PixelGenerationSampledRequest(
            prompt_formatted=prompt,
            prompt_len=0,
            output_len=None,
            encoded_images=[],
            ignore_eos=True,
            input_image_paths=input_image_paths or [],
            image_options=image_options,
        )


def sample_pixel_requests(inputs: SampleInputs) -> Samples:
    """Samples pixel-generation requests with the configured image options."""
    dataset = inputs.dataset
    assert isinstance(dataset, PixelBenchmarkDataset)
    config = inputs.config
    return dataset.sample_requests(
        seeds=inputs.seeds,
        num_requests=inputs.num_prompts,
        tokenizer=None,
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
