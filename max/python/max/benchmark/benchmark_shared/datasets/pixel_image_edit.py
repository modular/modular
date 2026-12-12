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

"""Image-edit pixel generation dataset, read from a local file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from max.benchmark.benchmark_shared.seeds import Seeds
from max.benchmark.benchmark_shared.tasks import VIDEO_GENERATION_TASKS

from .pixel import build_image_options, build_request
from .sampling import SampleInputs
from .types import PixelGenerationSampledRequest, RequestSamples, Samples


def sample_requests(
    data_path: str,
    num_requests: int,
    shuffle: bool = True,
    *,
    seeds: Seeds,
    image_width: int | None = None,
    image_height: int | None = None,
    image_steps: int | None = None,
    image_guidance_scale: float | None = None,
    image_negative_prompt: str | None = None,
    image_seed: int | None = None,
    num_frames: int | None = None,
) -> RequestSamples:
    """Samples requests from a JSONL file of prompts and input images.

    The image arguments set every request's image options.
    """
    dataset_file = Path(data_path)
    rows: list[dict[str, Any]] = []
    with open(dataset_file, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_num} in {dataset_file}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_num} in {dataset_file}"
                )
            rows.append(row)

    # Keep request count exact by trimming when large and repeating when small.
    if num_requests <= 0:
        return RequestSamples(requests=[])
    if not rows:
        raise ValueError("Dataset is empty.")
    if shuffle:
        rows = seeds.row_order().shuffled(rows)
    if len(rows) >= num_requests:
        rows = rows[:num_requests]
    else:
        factor = (num_requests // len(rows)) + 1
        rows = (rows * factor)[:num_requests]

    # TODO(MAX-PR): Support per-row image options in local-image datasets.
    cli_options = build_image_options(
        image_width=image_width,
        image_height=image_height,
        image_steps=image_steps,
        image_guidance_scale=image_guidance_scale,
        image_negative_prompt=image_negative_prompt,
        image_seed=image_seed,
        num_frames=num_frames,
    )
    requests: list[PixelGenerationSampledRequest] = []

    for row in rows:
        prompt = row.get("prompt")
        image_path_value = row.get("image_path")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "local-image dataset rows must include a non-empty 'prompt'."
            )
        if not isinstance(image_path_value, str) or not image_path_value:
            raise ValueError(
                "local-image dataset rows must include 'image_path'."
            )

        image_path = Path(image_path_value)
        if not image_path.is_absolute():
            image_path = dataset_file.parent / image_path
        image_path = image_path.resolve()
        if not image_path.exists():
            raise ValueError(f"Image path {image_path} does not exist.")

        requests.append(
            build_request(
                prompt=prompt,
                image_options=cli_options,
                input_image_paths=[str(image_path)],
            )
        )

    return RequestSamples(requests=requests)


def sample(inputs: SampleInputs) -> Samples:
    """Samples pixel-generation requests from the local image file."""
    schema = inputs.config.video_request_schema
    is_video = inputs.benchmark_task in VIDEO_GENERATION_TASKS
    if is_video and schema not in (None, "default"):
        # Only the synthetic-pixel dataset passes the schema fields through
        # to the request.
        raise ValueError(
            f"--video-request-schema {schema} supports only"
            " --dataset-name synthetic-pixel"
        )
    config = inputs.config
    return sample_requests(
        inputs.data_file,
        num_requests=inputs.num_prompts,
        seeds=inputs.seeds,
        image_width=config.image_width,
        image_height=config.image_height,
        image_steps=config.image_steps,
        image_guidance_scale=config.image_guidance_scale,
        image_negative_prompt=config.image_negative_prompt,
        image_seed=config.image_seed,
        num_frames=config.num_frames,
    )
