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
"""Tests for the cascade ``MAXTokenizer`` worker.

The ``encode``/``decode`` paths run against a real (small) HuggingFace
tokenizer -- ``HuggingFaceTB/SmolLM2-135M-Instruct`` -- deployed on the local
runtime, and are checked against the reference ``transformers`` tokenizer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import numpy as np
import pytest
from max.experimental.cascade import (
    ChatMessage,
    GenAIImageChunk,
    GenAITextChunk,
    LocalRuntime,
)
from max.experimental.cascade.core import InvalidRequestError
from max.experimental.cascade.core.pipeline_method import _pipeline_method_scope
from max.experimental.cascade.workers import max_tokenizer
from max.experimental.cascade.workers.max_tokenizer import (
    HFTokenizerOptions,
    MAXTokenizer,
    flatten_message,
)
from max.pipelines.lib import generate_local_model_path
from transformers import AutoTokenizer, PreTrainedTokenizerBase

REPO_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MESSAGES = [ChatMessage.text("user", "What is the capital of France?")]


def _model_path() -> str:
    """Resolve a cached local path for the test model, else the repo id."""
    try:
        return generate_local_model_path(REPO_ID)
    except FileNotFoundError:
        # Not pre-cached; fall back to the repo id so the HF hub downloads it
        # (requires network; the bazel target is tagged ``requires-network``).
        return REPO_ID


@pytest.fixture(scope="module")
def model_path() -> str:
    return _model_path()


@pytest.mark.asyncio
async def test_open_loads_real_tokenizer(model_path: str) -> None:
    tokenizer = MAXTokenizer(model_path)
    assert tokenizer._tokenizer is None
    async with tokenizer.open():
        assert isinstance(tokenizer._tokenizer, PreTrainedTokenizerBase)


def _reference_ids(reference: PreTrainedTokenizerBase) -> list[int]:
    """Chat-template ids the worker is expected to reproduce."""
    return list(
        reference.apply_chat_template(
            [{"role": "user", "content": "What is the capital of France?"}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
    )


@pytest.mark.asyncio
async def test_encode_chat_messages_matches_reference(model_path: str) -> None:
    reference = AutoTokenizer.from_pretrained(model_path)
    async with LocalRuntime() as rt, _pipeline_method_scope():
        tokenizer = await rt.deploy(MAXTokenizer(model_path))
        tokens = await (await tokenizer.encode(MESSAGES, None))
    assert tokens.dtype == np.int32
    assert tokens.tolist() == _reference_ids(reference)


@pytest.mark.asyncio
async def test_encode_joins_multipart_text(model_path: str) -> None:
    reference = AutoTokenizer.from_pretrained(model_path)
    split = [
        ChatMessage(
            role="user",
            content=[
                GenAITextChunk(text="What is the capital "),
                GenAITextChunk(text="of France?"),
            ],
        )
    ]
    async with LocalRuntime() as rt, _pipeline_method_scope():
        tokenizer = await rt.deploy(MAXTokenizer(model_path))
        tokens = await (await tokenizer.encode(split, None))
    # Text parts concatenate, so a split message tokenizes as one whole.
    assert tokens.tolist() == _reference_ids(reference)


@pytest.mark.asyncio
async def test_decode_roundtrip(model_path: str) -> None:
    reference = AutoTokenizer.from_pretrained(model_path)
    async with LocalRuntime() as rt, _pipeline_method_scope():
        tokenizer = await rt.deploy(MAXTokenizer(model_path))
        tokens = await (await tokenizer.encode(MESSAGES, None))
        decoded = await (await tokenizer.decode(tokens, True))
    # The worker wraps the HF tokenizer, so its decode must match the reference
    # decode of the same ids.
    assert decoded == reference.decode(
        _reference_ids(reference), skip_special_tokens=True
    )


def test_a_message_with_images_renders_its_blocks_in_order() -> None:
    image = GenAIImageChunk(url="http://example/x.png")
    message = ChatMessage(
        role="user",
        content=[image, GenAITextChunk(text="and"), image],
    )
    assert flatten_message(message)["content"] == [
        {"type": "image", "source": "request"},
        {"type": "text", "text": "and"},
        {"type": "image", "source": "request"},
    ]
    # Text alone stays one string, as the standard server renders it.
    text = ChatMessage(role="user", content=[GenAITextChunk(text="hi")])
    assert flatten_message(text)["content"] == "hi"


def test_an_image_in_a_tool_message_is_refused() -> None:
    message = ChatMessage(
        role="tool",
        content=[GenAIImageChunk(url="http://example/x.png")],
        tool_call_id="c",
    )
    with pytest.raises(InvalidRequestError, match="tool messages"):
        flatten_message(message)


@pytest.mark.parametrize("key", ["tools", "tokenize", "conversation"])
@pytest.mark.asyncio
async def test_encode_refuses_kwargs_the_server_sets(
    model_path: str, key: str
) -> None:
    async with LocalRuntime() as rt, _pipeline_method_scope():
        tokenizer = await rt.deploy(MAXTokenizer(model_path))
        with pytest.raises(
            InvalidRequestError, match=f"cannot set '{key}'"
        ) as info:
            await (await tokenizer.encode(MESSAGES, {key: None}))
    assert info.value.param == "chat_template_kwargs"


class _SlowTokenizer:
    """Blocks its thread like a long prompt does in a real tokenizer."""

    def apply_chat_template(
        self, *args: object, **kwargs: object
    ) -> dict[str, object]:
        time.sleep(0.5)
        return {"input_ids": np.array([[1, 2, 3]])}

    def encode(self, *args: object, **kwargs: object) -> list[int]:
        time.sleep(0.5)
        return [1, 2, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.encode(MESSAGES, None),
        lambda t: t.encode_with_tools(MESSAGES, [], None),
        lambda t: t.encode_prompt("What is the capital of France?"),
    ],
    ids=["encode", "encode_with_tools", "encode_prompt"],
)
async def test_slow_encode_leaves_the_event_loop_free(
    call: Callable[[MAXTokenizer], Awaitable[np.ndarray]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = MAXTokenizer(REPO_ID)
    monkeypatch.setattr(tokenizer, "_tokenizer", _SlowTokenizer())
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.create_task(tick())
    try:
        tokens = await call(tokenizer)
    finally:
        ticker.cancel()
    assert tokens.tolist() == [1, 2, 3]
    assert ticks >= 10


@pytest.mark.asyncio
async def test_encode_before_deploy_raises() -> None:
    tokenizer = MAXTokenizer(REPO_ID)
    with pytest.raises(AssertionError, match="must be deployed"):
        await tokenizer.encode(MESSAGES, None)


@pytest.mark.asyncio
async def test_hugging_face_loads_as_max_serve_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback tokenizer loads at ``--revision`` with
    ``--trust-remote-code`` and applies a ``--chat-template``."""
    loads: list[tuple[str, dict[str, object]]] = []

    class _Loaded:
        chat_template = "model's own"

    def from_pretrained(model_path: str, **kwargs: object) -> _Loaded:
        loads.append((model_path, kwargs))
        return _Loaded()

    monkeypatch.setattr(
        max_tokenizer.AutoTokenizer, "from_pretrained", from_pretrained
    )
    options = HFTokenizerOptions(
        revision="abc", trust_remote_code=True, chat_template="custom"
    )
    tokenizer = MAXTokenizer("org/m", hf=options)
    async with tokenizer.open():
        loaded: object = tokenizer._tokenizer
        assert isinstance(loaded, _Loaded)
        assert loaded.chat_template == "custom"
    assert loads == [("org/m", {"revision": "abc", "trust_remote_code": True})]
