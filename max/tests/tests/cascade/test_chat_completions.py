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
"""Tests for the chat-completion route adapter."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterable, AsyncIterator
from typing import Literal, cast

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from max.experimental.cascade import (
    GenAIChunk,
    GenAIImageChunk,
    GenAIInterface,
    GenAIReasoningChunk,
    GenAIRequest,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAIToolCall,
    LocalRuntime,
    Modality,
)
from max.experimental.cascade.core import InvalidRequestError
from max.experimental.cascade.pipelines.dummy_textgen import (
    build_dummy_textgen_pipeline,
)
from max.experimental.cascade.serve import all_routes, completions
from max.experimental.cascade.serve._request_metrics import start_request
from max.experimental.cascade.serve.cascade_fastapi import (
    CascadeFastAPI,
    _HttpMetricsMiddleware,
)
from max.experimental.cascade.serve.chat_completions import build_router
from max.experimental.cascade.serve.openai_chat_formatter import (
    DONE_SSE,
    OpenAIChatFormatter,
    _ChatAccumulator,
    _finish_reason,
)
from max.experimental.cascade.serve.openai_chat_pipeline import (
    _response_format,
    to_gen_ai_request,
)
from max.serve.config import Settings
from max.serve.schemas.openai import CreateChatCompletionRequest
from max.serve.telemetry.metrics import METRICS
from PIL import Image
from starlette.requests import Request
from starlette.types import Message, Receive, Scope, Send


@pytest.fixture()
async def runtime() -> AsyncIterator[LocalRuntime]:
    async with LocalRuntime() as rt:
        yield rt


@pytest.fixture()
async def client(runtime: LocalRuntime) -> AsyncIterator[AsyncClient]:
    pipeline = await build_dummy_textgen_pipeline()
    await pipeline.deploy(runtime)

    app = FastAPI()
    app.include_router(await build_router(pipeline, runtime))

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as c:
        yield c


@pytest.mark.asyncio
async def test_non_streaming_response(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "dummy"
    assert len(body["choices"]) == 1

    choice = body["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["role"] == "assistant"
    # The dummy pipeline always emits "A" tokens.
    assert choice["message"]["content"] == "AAA"


@pytest.mark.asyncio
async def test_streaming_response(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    # Parse SSE events from the response body.
    events = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            events.append(line[len("data: ") :])

    # Last event should be the [DONE] sentinel.
    assert events[-1] == "[DONE]"

    chunks = [json.loads(e) for e in events[:-1]]
    for chunk in chunks:
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == "dummy"

    # Three content frames, each carrying one "A".
    content_chunks = [
        c for c in chunks if c["choices"][0]["delta"].get("content")
    ]
    assert len(content_chunks) == 3
    for chunk in content_chunks:
        assert chunk["choices"][0]["delta"]["content"] == "A"

    # A terminal frame carries the finish reason.
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_multipart_content(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello "},
                        {"type": "text", "text": "world"},
                    ],
                }
            ],
            "max_tokens": 2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "AA"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_unsupported_content_type(
    client: AsyncClient, stream: bool
) -> None:
    # Streaming must reject just as loudly as non-streaming: the pipeline
    # translates before handing back a stream, so the rejection still lands on
    # the status line rather than truncating a 200 response body.
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "http://x"}}
                    ],
                }
            ],
            "max_tokens": 1,
            "stream": stream,
        },
    )
    assert resp.status_code == 400
    assert "image_url" in resp.json()["error"]["message"]


@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}},
    ],
)
@pytest.mark.asyncio
async def test_structured_output_without_the_flag_is_refused(
    client: AsyncClient, response_format: dict[str, object]
) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "response_format": response_format,
        },
    )
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert "--enable-structured-output" in error["message"]
    assert error["param"] == "response_format"


@pytest.mark.asyncio
async def test_text_response_format_is_served(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "response_format": {"type": "text"},
        },
    )
    assert resp.status_code == 200


class _SpyPipeline(GenAIInterface):
    """Records the :class:`GenAIRequest` forwarded by the route."""

    def __init__(self) -> None:
        self.last_request: GenAIRequest | None = None

    def supported_input_modalities(self) -> set[Modality]:
        """Accept text and image prompts."""
        return {Modality.TEXT, Modality.IMAGE}

    def supported_output_modalities(self) -> set[Modality]:
        """Emit assistant text, reasoning, and tool calls."""
        return {Modality.TEXT}

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        self.last_request = req

        async def _stream() -> AsyncIterator[GenAIChunk]:
            for _ in range(req.text.num_tokens or 10):
                yield GenAITextChunk(text="A")

        return _stream()


@pytest.fixture()
async def spy() -> _SpyPipeline:
    return _SpyPipeline()


@pytest.fixture()
async def spy_client(
    runtime: LocalRuntime, spy: _SpyPipeline
) -> AsyncIterator[AsyncClient]:
    app = FastAPI()
    app.include_router(await build_router(spy, runtime))
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as c:
        yield c


@pytest.mark.asyncio
async def test_forwards_all_sampling_fields(
    spy_client: AsyncClient, spy: _SpyPipeline
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "min_tokens": 2,
            "ignore_eos": True,
            "temperature": 0.5,
            "top_k": 7,
            "top_p": 0.9,
            "min_p": 0.1,
            "thinking_temperature": 0.3,
            "seed": 1234,
            "frequency_penalty": 0.25,
            "presence_penalty": -0.5,
            "repetition_penalty": 1.1,
            "stop": ["END", "STOP"],
            "stop_token_ids": [1, 2, 3],
        },
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    req = spy.last_request.text
    assert req.num_tokens == 4
    assert req.min_new_tokens == 2
    assert req.ignore_eos is True
    assert req.temperature == 0.5
    assert req.top_k == 7
    assert req.top_p == 0.9
    assert req.min_p == 0.1
    assert req.thinking_temperature == 0.3
    assert req.seed == 1234
    assert req.frequency_penalty == 0.25
    assert req.presence_penalty == -0.5
    assert req.repetition_penalty == 1.1
    assert req.stop == ["END", "STOP"]
    assert req.stop_token_ids == [1, 2, 3]


@pytest.mark.asyncio
async def test_max_completion_tokens_supersedes_max_tokens(
    spy_client: AsyncClient, spy: _SpyPipeline
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "max_completion_tokens": 6,
        },
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    assert spy.last_request.text.num_tokens == 6


@pytest.mark.asyncio
async def test_stop_string_is_normalized_to_list(
    spy_client: AsyncClient, spy: _SpyPipeline
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stop": "END",
        },
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    assert spy.last_request.text.stop == ["END"]


@pytest.mark.asyncio
async def test_defaults_when_fields_absent(
    spy_client: AsyncClient, spy: _SpyPipeline
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    req = spy.last_request.text
    # Unset sampling fields fall back to "use the model / server default".
    assert req.num_tokens is None
    assert req.temperature is None
    assert req.top_k is None
    assert req.top_p is None
    assert req.min_p is None
    assert req.seed is None
    assert req.frequency_penalty is None
    assert req.presence_penalty is None
    assert req.repetition_penalty is None
    assert req.stop is None
    assert req.stop_token_ids is None


def _user_parts(*parts: dict[str, object]) -> dict[str, object]:
    return {
        "model": "dummy",
        "messages": [{"role": "user", "content": list(parts)}],
        "max_tokens": 1,
    }


def _png(width: int, height: int) -> bytes:
    """A blank RGB PNG, which compresses to far less than it decodes to."""
    out = io.BytesIO()
    Image.new("RGB", (width, height)).save(out, format="PNG")
    return out.getvalue()


def _data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


@pytest.mark.asyncio
async def test_an_image_reaches_the_pipeline_as_bytes_in_order(
    spy_client: AsyncClient, spy: _SpyPipeline
) -> None:
    png = _png(2, 2)
    data_url = _data_url(png)
    resp = await spy_client.post(
        "/v1/chat/completions",
        json=_user_parts(
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": "b"},
        ),
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    assert spy.last_request.messages[0].content == [
        GenAITextChunk(text="a"),
        GenAIImageChunk(data=png),
        GenAITextChunk(text="b"),
    ]


@pytest.mark.parametrize(
    ("images", "reason"),
    [
        # Each fits the budget; together they decode past it.
        ([_png(100, 100)] * 2, "maximum media size"),
        ([b"not an image"], "unreadable image"),
    ],
)
@pytest.mark.asyncio
async def test_images_are_held_to_the_media_budget_from_their_headers(
    runtime: LocalRuntime,
    spy: _SpyPipeline,
    images: list[bytes],
    reason: str,
) -> None:
    app = FastAPI()
    app.include_router(
        await build_router(
            spy, runtime, settings=Settings(max_media_bytes=50_000)
        )
    )
    parts: list[dict[str, object]] = [
        {"type": "image_url", "image_url": {"url": _data_url(image)}}
        for image in images
    ]
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post("/v1/chat/completions", json=_user_parts(*parts))
    assert resp.status_code == 400
    assert reason in resp.json()["error"]["message"]
    assert spy.last_request is None


@pytest.mark.parametrize(
    ("part", "reason"),
    [
        (
            {"type": "image_url", "image_url": {"url": "http://[::1"}},
            "malformed",
        ),
        ({"type": "video_url", "video_url": {"url": "http://x"}}, "video_url"),
    ],
)
@pytest.mark.asyncio
async def test_an_image_url_or_video_the_route_cannot_take_is_a_400(
    spy_client: AsyncClient,
    spy: _SpyPipeline,
    part: dict[str, object],
    reason: str,
) -> None:
    resp = await spy_client.post("/v1/chat/completions", json=_user_parts(part))
    assert resp.status_code == 400
    assert reason in resp.json()["error"]["message"]
    assert spy.last_request is None


async def _sse_frames(
    chunks: list[GenAIChunk],
) -> list[bytes]:
    """Run ``format_stream`` over ``chunks`` and collect its SSE frames."""

    async def _iter() -> AsyncIterator[GenAIChunk]:
        for chunk in chunks:
            yield chunk

    formatter = OpenAIChatFormatter()
    # A streaming worker_method returns the async iterator when called directly
    # on the instance (the proxy path returns a ResultIter handle instead).
    stream = cast(
        "AsyncIterator[bytes]",
        formatter.format_stream(
            _iter(),
            "m",
            "req-1",
            0,
            False,
            1,
            "/v1/chat/completions",
            0.0,
            "first",
        ),
    )
    return [frame async for frame in stream]


@pytest.mark.asyncio
async def test_text_free_chunks_are_not_framed() -> None:
    """A chunk carrying only a token count produces no SSE delta."""
    frames = await _sse_frames(
        [
            GenAITextChunk(text="hi", num_tokens=1),
            GenAITextChunk(text="", num_tokens=1),
        ]
    )

    # One content frame, then the finish_reason frame and the DONE sentinel.
    assert sum(b'"content":"hi"' in frame for frame in frames) == 1
    assert not any(b'"content":""' in frame for frame in frames)
    assert frames[-1] == DONE_SSE


@pytest.mark.asyncio
async def test_text_free_chunk_alone_still_terminates_the_stream() -> None:
    """A response whose only chunk is text-free still closes cleanly."""
    frames = await _sse_frames([GenAITextChunk(text="", num_tokens=1)])

    assert not any(b'"content":""' in frame for frame in frames)
    assert frames[-1] == DONE_SSE


_THERE = GenAITextChunk(text="there", num_tokens=1)


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            [GenAITextChunk(text="hi", num_tokens=1), _THERE], id="text"
        ),
        pytest.param(
            [GenAIReasoningChunk(text="hm", num_tokens=1), _THERE],
            id="reasoning",
        ),
        # The FormatSpec parser's chunks open with a call.
        pytest.param(
            [GenAIToolCall(index=0, id="call_1", name="f", arguments="{}")],
            id="tool_call",
        ),
        # Then the finish frame is the first.
        pytest.param([], id="empty"),
    ],
)
@pytest.mark.asyncio
async def test_only_the_first_streamed_delta_names_the_assistant(
    chunks: list[GenAIChunk],
) -> None:
    frames = await _sse_frames(chunks)
    roles = [
        json.loads(frame.removeprefix(b"data: "))["choices"][0]["delta"]["role"]
        for frame in frames
        if frame != DONE_SSE
    ]
    assert roles == ["assistant"] + [None] * (len(roles) - 1)


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            [GenAIReasoningChunk(text="hm", num_tokens=1)], id="reasoning"
        ),
        pytest.param(
            [GenAIToolCall(index=0, id="call_1", name="f", arguments="{}")],
            id="tool_call",
        ),
    ],
)
def test_a_message_without_text_has_empty_content(
    chunks: list[GenAIChunk],
) -> None:
    accumulator = _ChatAccumulator()
    for chunk in chunks:
        accumulator.add(chunk)
    assert accumulator.message(emit_reasoning_content=True).content == ""


def _format_request(
    response_format: object,
) -> CreateChatCompletionRequest:
    return CreateChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        response_format=response_format,  # type: ignore[arg-type]
    )


def test_response_format_json_object_normalizes_to_schema() -> None:
    request = _format_request({"type": "json_object"})
    assert _response_format(request, True) == {
        "type": "json_schema",
        "json_schema": {"type": "object"},
    }


def test_response_format_json_schema_carries_the_schema() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    request = _format_request(
        {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}
    )
    assert _response_format(request, True) == {
        "type": "json_schema",
        "json_schema": schema,
    }


@pytest.mark.parametrize("kind", ["json_object", "json_schema"])
def test_response_format_requires_the_server_flag(kind: str) -> None:
    body: dict[str, object] = {"type": kind}
    if kind == "json_schema":
        body["json_schema"] = {"name": "a", "schema": {"type": "object"}}
    request = _format_request(body)
    with pytest.raises(ValueError, match="enable-structured-output"):
        _response_format(request, False)


def test_response_format_names_a_worker_that_cannot_enforce_it() -> None:
    with pytest.raises(
        InvalidRequestError, match="does not enforce a grammar"
    ) as info:
        _response_format(
            _format_request({"type": "json_object"}),
            True,
            "the worker does not enforce a grammar yet",
        )
    assert info.value.param == "response_format"


def test_response_format_without_the_flag_keeps_the_standard_message() -> None:
    with pytest.raises(ValueError, match="--enable-structured-output"):
        _response_format(
            _format_request({"type": "json_object"}),
            False,
            "the worker does not enforce a grammar yet",
        )


def test_response_format_text_is_ignored() -> None:
    request = _format_request({"type": "text"})
    assert _response_format(request, False) is None


def test_chat_template_kwargs_reach_the_request() -> None:
    def kwargs(**fields: object) -> dict[str, object] | None:
        request = CreateChatCompletionRequest.model_validate(
            {"model": "m", "messages": [{"role": "user", "content": "x"}]}
            | fields
        )
        return to_gen_ai_request(request, False).chat_template_kwargs

    assert kwargs() is None
    assert kwargs(chat_template_kwargs={"enable_thinking": False}) == {
        "enable_thinking": False
    }
    # As in the standard server, a top-level effort folds into the kwargs.
    folded = kwargs(reasoning_effort="none")
    assert folded is not None and folded["enable_thinking"] is False


@pytest.fixture()
async def served_client(runtime: LocalRuntime) -> AsyncIterator[AsyncClient]:
    """A client for the chat route behind cascade's HTTP middleware."""
    pipeline = await build_dummy_textgen_pipeline()
    await pipeline.deploy(runtime)
    app = CascadeFastAPI()
    app.include_router(await build_router(pipeline, runtime))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


@pytest.fixture()
def running_gauge(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record every change the routes make to the running-requests gauge."""
    changes: list[int] = []
    monkeypatch.setattr(METRICS, "reqs_running", changes.append)
    return changes


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_rejected_request_clears_the_running_gauge(
    served_client: AsyncClient, running_gauge: list[int], stream: bool
) -> None:
    resp = await served_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "http://x"}}
                    ],
                }
            ],
            "max_tokens": 1,
            "stream": stream,
        },
    )
    assert resp.status_code == 400
    assert running_gauge == [1, -1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_finished_request_clears_the_running_gauge_once(
    served_client: AsyncClient, running_gauge: list[int], stream: bool
) -> None:
    resp = await served_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "stream": stream,
        },
    )
    assert resp.status_code == 200
    assert running_gauge == [1, -1]


async def _salt_app(
    route: Literal["chat", "completions"],
    spy: _SpyPipeline,
    runtime: LocalRuntime,
    honors: bool,
) -> FastAPI:
    settings = Settings(use_client_cache_salt=honors)
    app = FastAPI()
    if route == "chat":
        app.include_router(await build_router(spy, runtime, settings=settings))
    else:
        app.include_router(await completions.build_router(spy, settings))
    return app


_SALT_BODIES: dict[str, tuple[str, dict[str, object]]] = {
    "chat": (
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hi"}]},
    ),
    "completions": ("/v1/completions", {"prompt": "hi"}),
}


@pytest.mark.parametrize("route", ["chat", "completions"])
@pytest.mark.parametrize(
    ("honors", "headers", "body_salt", "expected"),
    [
        (True, {"X-Cache-Salt": "from-header"}, "from-body", "from-header"),
        (True, {}, "from-body", "from-body"),
        (True, {}, None, None),
        (False, {"X-Cache-Salt": "from-header"}, "from-body", None),
    ],
)
@pytest.mark.asyncio
async def test_the_cache_salt_reaches_the_pipeline_when_honored(
    spy: _SpyPipeline,
    runtime: LocalRuntime,
    route: Literal["chat", "completions"],
    honors: bool,
    headers: dict[str, str],
    body_salt: str | None,
    expected: str | None,
) -> None:
    # The standard server's rule: the header wins, and neither counts unless
    # MAX_SERVE_USE_CLIENT_CACHE_SALT is on.
    path, body = _SALT_BODIES[route]
    app = await _salt_app(route, spy, runtime, honors)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            path,
            headers=headers,
            json={
                "model": "",
                "max_tokens": 1,
                **body,
                **({"cache_salt": body_salt} if body_salt else {}),
            },
        )
    assert resp.status_code == 200, resp.text
    assert spy.last_request is not None
    assert spy.last_request.text.cache_salt == expected


@pytest.mark.asyncio
async def test_completions_forward_the_dkv_cache_hint(
    spy: _SpyPipeline,
) -> None:
    app = FastAPI()
    app.include_router(await completions.build_router(spy))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/completions",
            json={
                "model": "",
                "prompt": "hi",
                "max_tokens": 1,
                "dkv_cache_hint": {"blocks": [1, 2]},
            },
        )
    assert resp.status_code == 200
    assert spy.last_request is not None
    assert spy.last_request.text.dkv_cache_hint == {"blocks": [1, 2]}


class _RefusingPipeline(GenAIInterface):
    """Raises the refusal a model worker sends once the stream starts."""

    def __init__(self, refusal: Exception) -> None:
        self.refusal = refusal

    def supported_input_modalities(self) -> set[Modality]:
        """Accept text prompts."""
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        """Emit assistant text."""
        return {Modality.TEXT}

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        async def _stream() -> AsyncIterator[GenAIChunk]:
            raise self.refusal
            yield GenAITextChunk(text="")

        return _stream()


@pytest.mark.parametrize(
    ("refusal", "code", "param"),
    [
        (
            InvalidRequestError("the Mach engine does not support min_p"),
            "400",
            "",
        ),
        (
            InvalidRequestError(
                "input length 9 exceeds the model's context length",
                code="context_length_exceeded",
            ),
            "context_length_exceeded",
            "",
        ),
        (
            InvalidRequestError(
                'named tool "absent" is absent from the tools array',
                param="tool_choice",
            ),
            "400",
            "tool_choice",
        ),
    ],
)
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_a_refused_request_is_a_400_with_the_reason(
    runtime: LocalRuntime,
    refusal: InvalidRequestError,
    code: str,
    param: str,
    route: str,
    stream: bool,
) -> None:
    app = CascadeFastAPI()
    app.include_router(
        await all_routes.build_router(_RefusingPipeline(refusal), runtime)
    )
    body: dict[str, object] = {"model": "", "max_tokens": 1, "stream": stream}
    if route == "/v1/completions":
        body["prompt"] = "hi"
    else:
        body["messages"] = [{"role": "user", "content": "hi"}]
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(route, json=body)
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert error["message"] == str(refusal)
    assert error["code"] == code
    assert error["param"] == param
    assert error["type"] == "invalid_request_error"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_a_worker_failure_stays_a_500(
    runtime: LocalRuntime, stream: bool
) -> None:
    app = CascadeFastAPI()
    app.include_router(
        await all_routes.build_router(
            _RefusingPipeline(RuntimeError("the engine failed")), runtime
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as c:
        resp = await c.post(
            "/v1/chat/completions",
            json={
                "model": "",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
            },
        )
    assert resp.status_code == 500


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "function": {"name": "lookup"}}],
)
@pytest.mark.asyncio
async def test_a_tool_choice_cascade_cannot_force_is_refused(
    spy_client: AsyncClient, tool_choice: object
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "tool_choice": tool_choice,
        },
    )
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert "tool_choice" in error["message"]
    assert error["param"] == "tool_choice"


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
@pytest.mark.asyncio
async def test_an_auto_or_none_tool_choice_is_served(
    spy_client: AsyncClient, spy: _SpyPipeline, tool_choice: str
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "tool_choice": tool_choice,
            "max_tokens": 1,
        },
    )
    assert resp.status_code == 200
    assert spy.last_request is not None
    assert spy.last_request.tool_choice == tool_choice
    assert spy.last_request.constraints_json is None


# The llm-fuzz ``malformed_tool_*`` shapes that must be rejected.
_MALFORMED_TOOLS = {
    "missing_type": {"function": {"name": "lookup"}},
    "missing_function": {"type": "function"},
    "wrong_type": {"type": "invalid", "function": {"name": "lookup"}},
    "missing_name": {
        "type": "function",
        "function": {"description": "test", "parameters": {}},
    },
    "parameters_not_object": {
        "type": "function",
        "function": {"name": "lookup", "parameters": "string"},
    },
    "string": "not a tool object",
    "number": 42,
    "null": None,
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tool", _MALFORMED_TOOLS.values(), ids=_MALFORMED_TOOLS
)
@pytest.mark.asyncio
async def test_a_malformed_tool_is_a_400(
    served_client: AsyncClient, tool: object, stream: bool
) -> None:
    resp = await served_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool],
            "max_tokens": 1,
            "stream": stream,
        },
    )
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert error["param"] == "tools"
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "400"


class _PlanningSpy(_SpyPipeline):
    """A spy for a pipeline that plans the request's constraints itself."""

    plans_constraints = True
    structured_output_enabled = True


_ORDERED_SCHEMA = {
    "type": "object",
    "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}},
    "required": ["zeta", "alpha"],
}


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "function": {"name": "lookup"}}],
)
@pytest.mark.asyncio
async def test_a_pipeline_that_plans_constraints_takes_a_forced_tool_choice(
    runtime: LocalRuntime, tool_choice: object
) -> None:
    spy = _PlanningSpy()
    app = FastAPI()
    app.include_router(await build_router(spy, runtime))
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": _ORDERED_SCHEMA},
        }
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "a", "strict": True, "schema": _ORDERED_SCHEMA},
    }
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/chat/completions",
            json={
                "model": "dummy",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": tool_choice,
                "response_format": response_format,
                "parallel_tool_calls": False,
                "stop": "END",
                "reasoning_effort": "high",
                "max_tokens": 1,
            },
        )
    assert resp.status_code == 200, resp.text
    assert spy.last_request is not None
    # The plan enforces the forced choice; the generic field only says one
    # may be called.
    assert spy.last_request.tool_choice == "auto"
    constraints_json = spy.last_request.constraints_json
    assert constraints_json is not None
    constraints = json.loads(constraints_json)
    # The plan reads reasoning from the kwargs the prompt renders with, which
    # fold in the top-level effort.
    kwargs = spy.last_request.chat_template_kwargs
    assert kwargs is not None and kwargs["reasoning_effort"] == "high"
    assert constraints == {
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "parallel_tool_calls": False,
        "stop": "END",
        "chat_template_kwargs": kwargs,
    }
    # The grammar enforces property order, so the client's must survive.
    for schema in (
        constraints["tools"][0]["function"]["parameters"],
        constraints["response_format"]["json_schema"]["schema"],
    ):
        assert list(schema["properties"]) == ["zeta", "alpha"]


@pytest.mark.parametrize(
    ("field", "named"),
    [
        ({"logprobs": True}, "logprobs"),
        ({"logprobs": False, "top_logprobs": 2}, "logprobs"),
        ({"n": 2}, "n > 1"),
        ({"logit_bias": {"42": 5}}, "logit_bias"),
    ],
)
@pytest.mark.asyncio
async def test_an_unserved_chat_field_is_refused(
    spy_client: AsyncClient, field: dict[str, object], named: str
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            **field,
        },
    )
    assert resp.status_code == 400
    assert named in resp.json()["error"]["message"]


@pytest.mark.asyncio
async def test_neutral_values_of_unserved_fields_are_served(
    spy_client: AsyncClient,
) -> None:
    resp = await spy_client.post(
        "/v1/chat/completions",
        json={
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "logprobs": False,
            "n": 1,
            "logit_bias": {},
        },
    )
    assert resp.status_code == 200


@pytest.mark.parametrize(
    ("field", "named"),
    [
        ({"logprobs": 0}, "logprobs"),
        ({"n": 3}, "n > 1"),
        ({"logit_bias": {"42": 5}}, "logit_bias"),
    ],
)
@pytest.mark.asyncio
async def test_an_unserved_completion_field_is_refused(
    spy: _SpyPipeline, field: dict[str, object], named: str
) -> None:
    app = FastAPI()
    app.include_router(await completions.build_router(spy))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/completions",
            json={"model": "", "prompt": "hi", "max_tokens": 1, **field},
        )
    assert resp.status_code == 400
    assert named in resp.json()["error"]["message"]


def _sse_ids(body: str) -> set[str]:
    return {
        json.loads(line.removeprefix("data: "))["id"]
        for line in body.splitlines()
        if line.startswith("data: {")
    }


@pytest.mark.parametrize(
    ("route", "body", "prefix"),
    [
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "chatcmpl-",
        ),
        ("/v1/completions", {"prompt": "hi"}, "cmpl-"),
    ],
)
@pytest.mark.asyncio
async def test_each_response_has_its_own_id(
    runtime: LocalRuntime, route: str, body: dict[str, object], prefix: str
) -> None:
    app = FastAPI()
    app.include_router(await all_routes.build_router(_TokenPipeline(), runtime))
    request = {"model": "", "max_tokens": 2, **body}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        ids = [
            (await c.post(route, json=request)).json()["id"] for _ in range(2)
        ]
        streamed = await c.post(route, json={**request, "stream": True})
    stream_ids = _sse_ids(streamed.text)
    assert len(stream_ids) == 1
    assert len({*ids, *stream_ids}) == 3
    assert all(i.startswith(prefix) for i in {*ids, *stream_ids})


class _TokenPipeline(GenAIInterface):
    """Emits one single-token text chunk per requested token."""

    def supported_input_modalities(self) -> set[Modality]:
        """Accept text prompts."""
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        """Emit assistant text."""
        return {Modality.TEXT}

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        async def _stream() -> AsyncIterator[GenAIChunk]:
            for _ in range(req.text.num_tokens or 0):
                yield GenAITextChunk(text="A", num_tokens=1)

        return _stream()


@pytest.mark.asyncio
async def test_served_chat_stream_coalesces_by_the_settings(
    runtime: LocalRuntime,
) -> None:
    app = FastAPI()
    app.include_router(
        await all_routes.build_router(
            _TokenPipeline(),
            runtime,
            settings=Settings(stream_min_chunk_tokens=4),
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/chat/completions",
            json={
                "model": "",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": True,
            },
        )
    assert resp.status_code == 200
    contents = [
        line
        for line in resp.text.splitlines()
        if line.startswith("data: {") and '"content":"' in line.replace(" ", "")
    ]
    assert len(contents) == 2, resp.text


class _CachedPipeline(_TokenPipeline):
    """Leads its tokens with the metadata a prefix-cache hit reports."""

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        tokens = await super()._generate_iterator(req)

        async def _stream() -> AsyncIterator[GenAIChunk]:
            yield GenAIStreamMetadata(cached_prompt_tokens=6)
            async for chunk in tokens:
                yield chunk
            yield GenAITextChunk(text="", prompt_tokens=8)

        return _stream()


@pytest.mark.parametrize(
    "path, body",
    [
        pytest.param(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            id="chat",
        ),
        pytest.param("/v1/completions", {"prompt": "hi"}, id="completion"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.asyncio
async def test_usage_reports_the_cached_prompt_tokens(
    runtime: LocalRuntime, path: str, body: dict[str, object], stream: bool
) -> None:
    app = FastAPI()
    app.include_router(
        await all_routes.build_router(
            _CachedPipeline(),
            runtime,
            settings=Settings(stream_min_chunk_tokens=4),
        )
    )
    options = {"stream_options": {"include_usage": True}} if stream else {}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            path,
            json={
                "model": "",
                "max_tokens": 2,
                "stream": stream,
                **options,
                **body,
            },
        )
    assert resp.status_code == 200, resp.text
    if stream:
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in resp.text.splitlines()
            if line.startswith("data: {")
        ]
        usage = next(frame["usage"] for frame in frames if frame.get("usage"))
    else:
        usage = resp.json()["usage"]
    assert usage["prompt_tokens"] == 8
    assert usage["prompt_tokens_details"]["cached_tokens"] == 6


def test_finish_reason_without_a_token_budget_is_stop() -> None:
    assert _finish_reason(False, 50, None, None) == "stop"
    assert _finish_reason(False, 50, 50, None) == "length"
    assert completions._finish_reason(50, None, None) == "stop"
    assert completions._finish_reason(50, 50, None) == "length"


def test_a_reported_finish_reason_wins_over_the_budget_guess() -> None:
    assert _finish_reason(False, 2, 2, "stop") == "stop"
    assert _finish_reason(False, 1, 2, "length") == "length"
    assert _finish_reason(False, 1, None, "length") == "length"
    assert completions._finish_reason(2, 2, "stop") == "stop"
    assert completions._finish_reason(1, 2, "length") == "length"
    assert completions._finish_reason(1, None, "length") == "length"


def test_a_tool_call_replaces_only_stop() -> None:
    assert _finish_reason(True, 1, 2, "stop") == "tool_calls"
    assert _finish_reason(True, 1, 2, None) == "tool_calls"
    assert _finish_reason(True, 2, 2, "length") == "length"
    assert _finish_reason(True, 2, 2, None) == "length"


class _ReportingPipeline(_TokenPipeline):
    """Emits *emitted* tokens, then the finish reason a model worker reports."""

    def __init__(self, emitted: int, reason: Literal["stop", "length"]) -> None:
        super().__init__()
        self.emitted = emitted
        self.reason: Literal["stop", "length"] = reason

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        async def _stream() -> AsyncIterator[GenAIChunk]:
            yield GenAIStreamMetadata()
            for _ in range(self.emitted):
                yield GenAITextChunk(text="A", num_tokens=1)
            yield GenAIStreamMetadata(finish_reason=self.reason)

        return _stream()


@pytest.mark.parametrize(
    "path, body",
    [
        pytest.param(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            id="chat",
        ),
        pytest.param("/v1/completions", {"prompt": "hi"}, id="completion"),
    ],
)
@pytest.mark.parametrize(
    "emitted, reason",
    [
        pytest.param(2, "stop", id="eos_on_the_last_budgeted_token"),
        pytest.param(1, "length", id="context_length_before_the_budget"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.asyncio
async def test_the_response_reports_the_model_workers_finish_reason(
    runtime: LocalRuntime,
    path: str,
    body: dict[str, object],
    emitted: int,
    reason: Literal["stop", "length"],
    stream: bool,
) -> None:
    app = FastAPI()
    app.include_router(
        await all_routes.build_router(
            _ReportingPipeline(emitted, reason), runtime
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            path,
            json={"model": "", "max_tokens": 2, "stream": stream, **body},
        )
    assert resp.status_code == 200, resp.text
    if stream:
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in resp.text.splitlines()
            if line.startswith("data: {")
        ]
        reasons = [
            choice["finish_reason"]
            for frame in frames
            for choice in frame["choices"]
            if choice.get("finish_reason")
        ]
    else:
        reasons = [c["finish_reason"] for c in resp.json()["choices"]]
    assert reasons == [reason]


@pytest.mark.asyncio
async def test_served_completion_stream_coalesces_by_the_settings(
    runtime: LocalRuntime,
) -> None:
    app = FastAPI()
    app.include_router(
        await all_routes.build_router(
            _TokenPipeline(),
            runtime,
            settings=Settings(stream_min_chunk_tokens=4),
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/completions",
            json={"model": "", "prompt": "hi", "max_tokens": 8, "stream": True},
        )
    assert resp.status_code == 200
    texts = [
        line
        for line in resp.text.splitlines()
        if line.startswith("data: {")
        and '"text":"AAAA"' in line.replace(" ", "")
    ]
    assert len(texts) == 2, resp.text


class _QueueFullPipeline(_TokenPipeline):
    """Refuses every request as the Rust model worker does at capacity."""

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        async def _stream() -> AsyncIterator[GenAIChunk]:
            raise RuntimeError("RequestQueueFull: request queue is full")
            yield GenAITextChunk(text="A", num_tokens=1)

        return _stream()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        ),
        ("/v1/completions", {"prompt": "hi"}),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_a_rust_worker_queue_refusal_is_a_429(
    runtime: LocalRuntime, path: str, body: dict[str, object], stream: bool
) -> None:
    app = FastAPI()
    app.include_router(
        await all_routes.build_router(_QueueFullPipeline(), runtime)
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            path, json={"model": "", "max_tokens": 1, "stream": stream, **body}
        )
    assert resp.status_code == 429, resp.text
    assert resp.headers["retry-after"] == "1"
    assert resp.json()["error"]["type"] == "rate_limit_error"


@pytest.mark.asyncio
async def test_a_request_cancelled_before_its_body_clears_the_running_gauge(
    running_gauge: list[int],
) -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        start_request(Request(scope))
        raise asyncio.CancelledError

    scope: Scope = {
        "type": "http",
        "path": "/v1/chat/completions",
        "method": "POST",
        "headers": [],
    }

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        pass

    with pytest.raises(asyncio.CancelledError):
        await _HttpMetricsMiddleware(app)(scope, receive, send)
    assert running_gauge == [1, -1]


class _PromptEchoPipeline(GenAIInterface):
    """Answers each prompt with its own text, so choices can be told apart."""

    def __init__(self) -> None:
        self.prompts: list[str | list[int] | None] = []

    def supported_input_modalities(self) -> set[Modality]:
        """Accept text prompts."""
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        """Emit assistant text."""
        return {Modality.TEXT}

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        self.prompts.append(req.prompt)
        prompt = req.prompt
        assert prompt is not None
        if prompt == "fail":
            raise InvalidRequestError("refused")

        async def _stream() -> AsyncIterator[GenAIChunk]:
            yield GenAITextChunk(
                text=f"<{prompt}>", num_tokens=2, prompt_tokens=len(prompt)
            )

        return _stream()


async def _post_completion(
    pipeline: GenAIInterface, body: dict[str, object]
) -> tuple[int, str]:
    app = FastAPI()
    app.include_router(await completions.build_router(pipeline))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        resp = await c.post(
            "/v1/completions", json={"model": "", "max_tokens": 2, **body}
        )
    return resp.status_code, resp.text


@pytest.mark.parametrize(
    ("prompt", "prompts", "texts", "prompt_tokens"),
    [
        ("hi", ["hi"], ["<hi>"], 2),
        (["hi", "you"], ["hi", "you"], ["<hi>", "<you>"], 5),
        ([1, 2, 3], [[1, 2, 3]], ["<[1, 2, 3]>"], 3),
        ([[1, 2], [3]], [[1, 2], [3]], ["<[1, 2]>", "<[3]>"], 3),
    ],
)
@pytest.mark.asyncio
async def test_completions_answer_each_prompt_form(
    prompt: object,
    prompts: list[object],
    texts: list[str],
    prompt_tokens: int,
) -> None:
    pipeline = _PromptEchoPipeline()
    status, text = await _post_completion(pipeline, {"prompt": prompt})
    assert status == 200, text
    body = json.loads(text)
    assert sorted(pipeline.prompts, key=str) == sorted(prompts, key=str)
    assert [c["index"] for c in body["choices"]] == list(range(len(texts)))
    assert [c["text"] for c in body["choices"]] == texts
    assert body["usage"]["prompt_tokens"] == prompt_tokens
    assert body["usage"]["completion_tokens"] == 2 * len(texts)
    assert body["usage"]["total_tokens"] == prompt_tokens + 2 * len(texts)


@pytest.mark.asyncio
async def test_a_streamed_token_id_prompt_is_answered() -> None:
    pipeline = _PromptEchoPipeline()
    status, text = await _post_completion(
        pipeline,
        {
            "prompt": [1, 2],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert status == 200, text
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in text.splitlines()
        if line.startswith("data: {")
    ]
    assert pipeline.prompts == [[1, 2]]
    assert "".join(c["text"] for f in frames for c in f["choices"]) == (
        "<[1, 2]>"
    )
    assert {c["index"] for f in frames for c in f["choices"]} == {0}
    assert frames[-1]["usage"]["prompt_tokens"] == 2


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"prompt": []}, "must not be empty"),
        ({"prompt": [[1], []]}, "must not be empty"),
        ({"prompt": [2**31]}, "32 bits"),
        (
            {"prompt": ["a", "b"], "stream": True},
            "Streaming responses for multiple prompts",
        ),
    ],
)
@pytest.mark.asyncio
async def test_an_unanswerable_completion_prompt_is_refused(
    body: dict[str, object], detail: str
) -> None:
    pipeline = _PromptEchoPipeline()
    status, text = await _post_completion(pipeline, body)
    assert status == 400, text
    assert detail in text
    assert pipeline.prompts == []


@pytest.mark.asyncio
async def test_a_refused_prompt_refuses_the_whole_request() -> None:
    status, text = await _post_completion(
        _PromptEchoPipeline(), {"prompt": ["hi", "fail"]}
    )
    assert status == 400, text
    assert "refused" in text
