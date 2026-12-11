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
"""Checks LFM2-VL's text-only switch: an image cap of 0 builds no tower."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import NonCallableMock

import pytest
from max.pipelines.architectures.lfm2_vl.model_config import (
    Lfm2VlConfig,
    max_images_per_request,
)
from max.pipelines.architectures.lfm2_vl.network import Lfm2VlDecoder
from max.pipelines.architectures.lfm2_vl.tokenizer import _TextOnlyProcessor
from max.pipelines.architectures.lfm2_vl.vision.tower import Lfm2VlVision


def _pipeline(overrides: dict[str, Any]) -> Any:
    return SimpleNamespace(
        model=SimpleNamespace(vision_config_overrides=overrides)
    )


def test_the_image_cap_defaults_to_one() -> None:
    assert max_images_per_request(_pipeline({})) == 1
    assert max_images_per_request(_pipeline({"max_images_per_request": 0})) == 0


@pytest.mark.parametrize("cap", [2, -1, True, "0"])
def test_the_image_cap_is_zero_or_one(cap: object) -> None:
    with pytest.raises(ValueError, match="must be 0"):
        max_images_per_request(_pipeline({"max_images_per_request": cap}))


def test_other_override_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="accepts only"):
        max_images_per_request(_pipeline({"max_dynamic_patch": 4}))


def test_a_text_only_config_builds_no_tower() -> None:
    config = Lfm2VlConfig.__new__(Lfm2VlConfig)
    config.vision = None
    assert not Lfm2VlVision.is_enabled(config)
    # Without a tower the decoder takes no image inputs at all.
    assert Lfm2VlDecoder.vision_input_types(config, NonCallableMock()) is None
    config.vision = NonCallableMock()
    assert Lfm2VlVision.is_enabled(config)


def test_a_text_only_processor_refuses_images() -> None:
    delegate = NonCallableMock()
    processor = _TextOnlyProcessor(delegate, "images are not served")
    with pytest.raises(ValueError, match="images are not served"):
        processor(text="hi", images=[object()])
    with pytest.raises(ValueError, match="images are not served"):
        processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}]}]
        )
