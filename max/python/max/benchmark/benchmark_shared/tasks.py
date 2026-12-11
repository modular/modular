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

"""Names the benchmark tasks and the groups that share request handling."""

from __future__ import annotations

from typing import Literal

BenchmarkTask = Literal[
    "text-generation",
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
]

TEXT_GENERATION_TASKS: tuple[BenchmarkTask, ...] = ("text-generation",)

PIXEL_GENERATION_TASKS: tuple[BenchmarkTask, ...] = (
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
)

# Pixel-generation tasks that emit video. These route to the dedicated video
# endpoints on backends that have one (see VIDEO_GEN_DEFAULT_ENDPOINT in
# config.py).
VIDEO_GENERATION_TASKS: tuple[BenchmarkTask, ...] = (
    "text-to-video",
    "image-to-video",
)

# Pixel-generation tasks whose requests carry an input image.
IMAGE_INPUT_TASKS: tuple[BenchmarkTask, ...] = (
    "image-to-image",
    "image-to-video",
)
