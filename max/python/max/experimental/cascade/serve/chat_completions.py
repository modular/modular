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
"""Chat-completion HTTP route for cascade generative-AI pipelines.

Binds :class:`OpenAIChatCompletionPipeline` to a FastAPI path. The pipeline owns
the request and response translation, so this is only the HTTP surface.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from max.experimental.cascade.core import InvalidRequestError, Runtime
from max.experimental.cascade.interfaces.gen_ai import GenAIInterface
from max.experimental.cascade.serve._request_metrics import (
    start_request,
)
from max.experimental.cascade.serve.openai_chat_pipeline import (
    OpenAIChatCompletionPipeline,
)
from max.serve.config import Settings
from max.serve.router._cache_salt import get_cache_salt
from max.serve.schemas.openai import (
    CreateChatCompletionRequest,
    Error,
    ErrorResponse,
)
from max.serve.telemetry.metrics import METRICS
from max.serve.worker_interface import RequestQueueFull

_CAPACITY_MESSAGE = "Server is at capacity. Please retry later."
_BOUNDED_TOOL_CHOICES = frozenset({"auto", "required", "none"})


def _tool_choice_label(tool_choice: object) -> str:
    """Buckets ``tool_choice`` into the bounded label the metric declares."""
    if tool_choice is None:
        return "auto"
    if isinstance(tool_choice, str):
        return tool_choice if tool_choice in _BOUNDED_TOOL_CHOICES else "other"
    return "named"


def _capacity_response() -> JSONResponse:
    """Returns the same 429 body the standard server sends at admission."""
    body = ErrorResponse(
        error=Error(
            code="429",
            message=_CAPACITY_MESSAGE,
            param="",
            type="rate_limit_error",
        )
    ).model_dump()
    return JSONResponse(
        status_code=429, content=body, headers={"Retry-After": "1"}
    )


def _invalid_request_response(exc: ValueError) -> JSONResponse:
    """Returns the OpenAI 400 for a request the pipeline refused."""
    code, param = (
        (exc.code, exc.param)
        if isinstance(exc, InvalidRequestError)
        else (None, None)
    )
    body = ErrorResponse(
        error=Error(
            code=code or "400",
            message=str(exc),
            param=param or "",
            type="invalid_request_error",
        )
    ).model_dump()
    return JSONResponse(status_code=400, content=body)


async def _prime(stream: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Await the first frame so a rejection is still an HTTP status.

    Streaming commits its status line when the first body message goes out, so
    admission and translation errors have to surface before the caller starts
    forwarding frames. Awaiting the first frame does that, and matches the
    standard server, which also resolves the first chunk before opening SSE.
    """
    first = await stream.__anext__()

    async def frames() -> AsyncIterator[bytes]:
        yield first
        async for frame in stream:
            yield frame

    return frames()


async def build_router(
    pipeline: GenAIInterface,
    runtime: Runtime,
    emit_reasoning_content: bool = False,
    settings: Settings | None = None,
) -> APIRouter:
    """Build the OpenAI-style chat-completion route for a generative pipeline.

    The route pairs ``pipeline`` with an :class:`OpenAIChatCompletionPipeline`,
    which is an implementation detail of this adapter, so callers hand over a
    plain :class:`GenAIInterface`.

    Args:
        pipeline: The deployed pipeline to serve.
        runtime: The runtime ``pipeline`` is already deployed on; only the
            wrapper's own formatter worker is deployed here.
        emit_reasoning_content: Emit reasoning under ``reasoning_content``
            instead of ``reasoning``. A server-wide choice, so it is fixed onto
            the formatter worker at deploy time.
        settings: The server settings the stream formatter reads its minimum
            chunk size from and images are fetched under; ``None`` emits a
            frame per chunk and fetches with the default settings.
    """
    chat = OpenAIChatCompletionPipeline(
        pipeline,
        emit_reasoning_content,
        settings,
        getattr(pipeline, "structured_output_enabled", False),
        getattr(pipeline, "structured_output_unsupported", None),
        pipeline.plans_constraints,
    )
    await chat.deploy(runtime)
    honors_cache_salt = settings is not None and settings.use_client_cache_salt

    router = APIRouter()

    @router.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: CreateChatCompletionRequest,
        http_request: Request,
    ) -> Response | StreamingResponse:
        if request.tools:
            METRICS.tool_call_requests(_tool_choice_label(request.tool_choice))
            METRICS.tool_call_tools_per_request(len(request.tools))
        if pipeline.model_name and request.model not in (
            "",
            pipeline.model_name,
        ):
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Unknown model '{request.model}', currently serving "
                    f"'{pipeline.model_name}'."
                ),
            )
        request.cache_salt = get_cache_salt(
            http_request, request.cache_salt, honors_cache_salt
        )
        # Awaiting before building the response is what keeps a rejected
        # request a 400 (or 429 at admission): a StreamingResponse commits the
        # status line as soon as it starts.
        started = start_request(http_request)
        turn: Literal["first", "later"] = (
            "later"
            if any(
                message.get("role") == "assistant"
                for message in request.messages
            )
            else "first"
        )
        try:
            if request.stream:
                stream_options = request.stream_options or {}
                include_usage = bool(
                    isinstance(stream_options, dict)
                    and stream_options.get("include_usage")
                )
                frames = await _prime(
                    await chat.chat_completion_sse(
                        request, include_usage, started, turn
                    )
                )
                return StreamingResponse(frames, media_type="text/event-stream")
            return Response(
                content=await chat.chat_completion(request, started, turn),
                media_type="application/json",
            )
        except RequestQueueFull:
            return _capacity_response()
        except RuntimeError as exc:
            # A Rust worker's admission refusal reaches Python only as text.
            if not str(exc).startswith(f"{RequestQueueFull.__name__}:"):
                raise
            return _capacity_response()
        except ValueError as exc:
            return _invalid_request_response(exc)

    return router
