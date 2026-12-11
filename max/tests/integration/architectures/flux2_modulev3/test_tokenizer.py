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
"""CPU tests for the copied FLUX.2 tokenizer's klein encode path.

Uses mocked delegates so no checkpoint download is needed.
"""

from __future__ import annotations

from typing import Any

import pytest
from max.pipelines.architectures.flux2_modulev3.tokenizer import (
    tokenize_klein_text,
)


class _MockDelegate:
    """A minimal tokenizer delegate for the encode-path tests."""

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
        if kwargs.get("tokenize"):
            ids = list(range(1, 11))
            if kwargs.get("add_generation_prompt"):
                ids = ids + [11]
            return {"input_ids": [ids]}
        return "formatted prompt"

    def encode(
        self, text: str, add_special_tokens: bool = True, **kwargs: Any
    ) -> Any:
        if kwargs.get("return_attention_mask"):
            length = (
                10 if kwargs.get("max_length") is None else kwargs["max_length"]
            )
            return {
                "input_ids": list(range(length)),
                "attention_mask": [1] * length,
            }
        return list(range(10))

    def __call__(self, text: str, **kwargs: Any) -> Any:
        return self.encode(text, **kwargs)


@pytest.mark.asyncio
async def test_klein_encode_fn_branch() -> None:
    """``tokenize_klein_text`` pads to max_length and returns a mask."""
    out = tokenize_klein_text(_MockDelegate(), "a prompt", max_length=10)
    assert out["input_ids"] == list(range(10))
    assert out["attention_mask"] == [1] * 10


@pytest.mark.asyncio
async def test_klein_encode_fn_raises_when_too_long() -> None:
    """A prompt longer than max_length raises ``PromptTooLongError``."""
    from max.pipelines.context.exceptions import PromptTooLongError

    with pytest.raises(PromptTooLongError):
        tokenize_klein_text(_MockDelegate(), "a prompt", max_length=4)
