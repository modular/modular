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
"""Legacy OpenAI ``/v1/completions`` route for cascade text pipelines.

The standard server keeps this endpoint for public benchmarking and for the
orchestrator's routing middleware. Its prompt is plain text, tokenized with no
chat template, which :class:`~max.experimental.cascade.interfaces.gen_ai.GenAIRequest`
expresses with ``prompt`` rather than ``messages``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIInterface,
    GenAIRequest,
    GenAITextChunk,
    TextGenOptions,
)
from max.experimental.cascade.serve._request_metrics import (
    finish_request,
    start_request,
)
from max.experimental.cascade.serve.chat_completions import (
    _capacity_response,
    _invalid_request_response,
    _prime,
)
from max.experimental.cascade.serve.openai_chat_formatter import _coalesce
from max.experimental.cascade.serve.openai_chat_pipeline import (
    reject_unserved_fields,
)
from max.serve.config import Settings
from max.serve.schemas.openai import (
    CompletionResponseChoice,
    CompletionUsage,
    CreateCompletionRequest,
    CreateCompletionResponse,
)
from max.serve.worker_interface import RequestQueueFull
from openai.types.completion_choice import Logprobs
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)
from pydantic import BaseModel, Field

FinishReason = Literal["stop", "length", "content_filter"]


class _StreamChoice(BaseModel):
    """One choice in a streamed completion response."""

    index: int
    text: str
    logprobs: None = None
    finish_reason: FinishReason | None = None


class _StreamResponse(BaseModel):
    """One streamed completion frame, in the legacy shape."""

    id: str
    created: int
    model: str
    choices: list[_StreamChoice]
    object: Literal["text_completion"]
    usage: CompletionUsage | None = Field(default=None)


def _usage(prompt_tokens: int, completion_tokens: int) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=0),
    )


def _text_options(request: CreateCompletionRequest) -> TextGenOptions:
    """Map the request's sampling fields onto :class:`TextGenOptions`."""
    options = TextGenOptions(
        ignore_eos=request.ignore_eos,
        top_k=request.top_k,
        top_p=request.top_p,
        min_p=request.min_p,
        thinking_temperature=request.thinking_temperature,
        seed=request.seed,
        frequency_penalty=request.frequency_penalty,
        presence_penalty=request.presence_penalty,
        repetition_penalty=request.repetition_penalty,
        stop_token_ids=request.stop_token_ids,
        target_endpoint=request.target_endpoint,
        dkv_cache_hint=request.dkv_cache_hint,
    )
    if request.max_tokens is not None:
        options.num_tokens = request.max_tokens
    if request.min_tokens is not None:
        options.min_new_tokens = request.min_tokens
    if request.temperature is not None:
        options.temperature = request.temperature
    if request.stop is not None:
        options.stop = (
            [request.stop]
            if isinstance(request.stop, str)
            else list(request.stop)
        )
    return options


def _completion_prompt(request: CreateCompletionRequest) -> str:
    """Returns the request's single text prompt.

    Raises:
        HTTPException: If the request asks for token ids or several prompts,
            which the cascade pipeline does not take yet.
    """
    prompt = request.prompt
    if isinstance(prompt, str):
        return prompt
    raise HTTPException(
        status_code=400,
        detail=(
            "/v1/completions accepts a single text prompt under cascade; "
            "token-id and multi-prompt requests are not supported."
        ),
    )


def _finish_reason(
    completion_tokens: int, requested: int | None
) -> FinishReason:
    """Reports ``length`` exactly when the token budget stopped generation."""
    if requested is not None and completion_tokens >= requested:
        return "length"
    return "stop"


def _frame(
    response: _StreamResponse,
) -> bytes:
    return b"data: " + response.model_dump_json().encode("utf-8") + b"\n\n"


async def build_router(
    pipeline: GenAIInterface, settings: Settings | None = None
) -> APIRouter:
    """Build the legacy completion route for a deployed text pipeline."""
    router = APIRouter()
    min_chunk_tokens = (
        settings.stream_min_chunk_tokens if settings is not None else 1
    )

    @router.post("/v1/completions", response_model=None)
    async def completions(
        request: CreateCompletionRequest,
        http_request: Request,
    ) -> Response | StreamingResponse:
        header_target = http_request.headers.get("X-Target-Endpoint")
        if header_target:
            request.target_endpoint = header_target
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

        gen_request = GenAIRequest(
            prompt=_completion_prompt(request),
            text=_text_options(request),
        )
        requested = gen_request.text.num_tokens
        started = start_request(http_request)
        try:
            reject_unserved_fields(
                request.logprobs is not None, request.n, request.logit_bias
            )
            return await _respond(
                pipeline, request, gen_request, requested, started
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

    async def _respond(
        pipeline: GenAIInterface,
        request: CreateCompletionRequest,
        gen_request: GenAIRequest,
        requested: int | None,
        started: float,
    ) -> Response | StreamingResponse:
        if request.stream:
            stream_options = getattr(request, "stream_options", None) or {}
            include_usage = bool(
                isinstance(stream_options, dict)
                and stream_options.get("include_usage")
            )
            frames = await _prime(
                _stream(
                    pipeline,
                    gen_request,
                    request.model,
                    include_usage,
                    started,
                    min_chunk_tokens,
                )
            )
            return StreamingResponse(frames, media_type="text/event-stream")

        text = ""
        prompt_tokens = 0
        completion_tokens = 0
        first_token_at: float | None = None
        chunk_times: list[float] = []
        async for chunk in pipeline.generate(gen_request):
            text += _text_of(chunk)
            prompt_tokens = getattr(chunk, "prompt_tokens", 0) or prompt_tokens
            completion_tokens += getattr(chunk, "num_tokens", 0)
            if _text_of(chunk):
                now = time.monotonic()
                if first_token_at is None:
                    first_token_at = now
                else:
                    chunk_times.append(now)
        finish_request(
            path="/v1/completions",
            started=started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            turn=None,
            first_token_at=first_token_at,
            chunk_times=chunk_times,
        )
        body = CreateCompletionResponse(
            id=f"cmpl-{uuid.uuid4().hex}",
            object="text_completion",
            created=int(time.time()),
            model=request.model,
            choices=[
                CompletionResponseChoice(
                    index=0,
                    text=text,
                    logprobs=Logprobs(
                        text_offset=None,
                        token_logprobs=[],
                        tokens=None,
                        top_logprobs=[],
                    ),
                    finish_reason=_finish_reason(completion_tokens, requested),
                )
            ],
            usage=_usage(prompt_tokens, completion_tokens),
        )
        return Response(
            content=body.model_dump_json(), media_type="application/json"
        )

    return router


def _text_of(chunk: GenAIChunk) -> str:
    """Returns the assistant text a chunk contributes to a completion."""
    return chunk.text if isinstance(chunk, GenAITextChunk) else ""


async def _stream(
    pipeline: GenAIInterface,
    request: GenAIRequest,
    model: str,
    include_usage: bool,
    started: float,
    min_chunk_tokens: int = 1,
) -> AsyncIterator[bytes]:
    """Forward the chunk stream as legacy completion SSE frames."""
    request_id = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    prompt_tokens = 0
    completion_tokens = 0
    first_token_at: float | None = None
    chunk_times: list[float] = []
    async for chunk in _coalesce(pipeline.generate(request), min_chunk_tokens):
        prompt_tokens = getattr(chunk, "prompt_tokens", 0) or prompt_tokens
        completion_tokens += getattr(chunk, "num_tokens", 0)
        text = _text_of(chunk)
        if not text:
            continue
        now = time.monotonic()
        if first_token_at is None:
            first_token_at = now
        else:
            chunk_times.append(now)
        yield _frame(
            _StreamResponse(
                id=request_id,
                created=created,
                model=model,
                object="text_completion",
                choices=[_StreamChoice(index=0, text=text)],
            )
        )
    yield _frame(
        _StreamResponse(
            id=request_id,
            created=created,
            model=model,
            object="text_completion",
            choices=[
                _StreamChoice(
                    index=0,
                    text="",
                    finish_reason=_finish_reason(
                        completion_tokens, request.text.num_tokens
                    ),
                )
            ],
        )
    )
    if include_usage:
        yield _frame(
            _StreamResponse(
                id=request_id,
                created=created,
                model=model,
                object="text_completion",
                choices=[],
                usage=_usage(prompt_tokens, completion_tokens),
            )
        )
    finish_request(
        path="/v1/completions",
        started=started,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        turn=None,
        first_token_at=first_token_at,
        chunk_times=chunk_times,
    )
    yield b"data: [DONE]\n\n"
