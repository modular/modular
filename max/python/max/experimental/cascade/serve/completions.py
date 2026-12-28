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
chat template, or token ids that skip the tokenizer.
:class:`~max.experimental.cascade.interfaces.gen_ai.GenAIRequest` expresses
either with ``prompt`` rather than ``messages``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIInterface,
    GenAIRequest,
    GenAIStreamMetadata,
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
from max.serve.router._cache_salt import get_cache_salt
from max.serve.schemas.openai import (
    CompletionResponseChoice,
    CompletionUsage,
    CreateCompletionRequest,
    CreateCompletionResponse,
)
from max.serve.worker_interface import RequestQueueFull
from max.support._taskgroups import CancelGroup
from openai.types.completion_choice import Logprobs
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)
from pydantic import BaseModel, Field

FinishReason = Literal["stop", "length", "content_filter"]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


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


def _usage(
    prompt_tokens: int, cached_tokens: int, completion_tokens: int
) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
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
        dkv_cache_hint=request.dkv_cache_hint,
        cache_salt=request.cache_salt,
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


def _completion_prompts(
    request: CreateCompletionRequest,
) -> list[str] | list[list[int]]:
    """Returns the request's prompts, one per choice.

    Accepts the four forms the standard server takes: a string, a list of
    strings, a list of token ids, and a list of token-id lists.

    Raises:
        HTTPException: If there is no prompt, a token-id prompt is empty or
            holds an id that does not fit in 32 bits, or a streamed request
            has more than one prompt.
    """
    prompt = request.prompt
    prompts: list[str] | list[list[int]]
    if isinstance(prompt, str):
        prompts = [prompt]
    elif prompt and isinstance(prompt[0], int):
        prompts = [cast(list[int], prompt)]
    else:
        prompts = cast(list[str] | list[list[int]], prompt)
    if not prompts:
        raise HTTPException(status_code=400, detail="prompt must not be empty.")
    for ids in prompts:
        if isinstance(ids, str):
            continue
        if not ids:
            raise HTTPException(
                status_code=400, detail="A token-id prompt must not be empty."
            )
        if not all(_INT32_MIN <= token_id <= _INT32_MAX for token_id in ids):
            raise HTTPException(
                status_code=400,
                detail="Prompt token ids must fit in 32 bits.",
            )
    if request.stream and len(prompts) > 1:
        # TODO(MXSERV-1350): Merge the per-prompt streams.
        raise HTTPException(
            status_code=400,
            detail="Streaming responses for multiple prompts is not supported",
        )
    return prompts


def _finish_reason(
    completion_tokens: int,
    requested: int | None,
    reported: Literal["stop", "length"] | None,
) -> FinishReason:
    """Returns why generation ended.

    The model worker's *reported* reason wins. Without one, ``length`` means
    the token budget stopped generation.
    """
    if reported is not None:
        return reported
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
    honors_cache_salt = settings is not None and settings.use_client_cache_salt

    @router.post("/v1/completions", response_model=None)
    async def completions(
        request: CreateCompletionRequest,
        http_request: Request,
    ) -> Response | StreamingResponse:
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
        text_options = _text_options(request)
        gen_requests = [
            GenAIRequest(prompt=prompt, text=text_options)
            for prompt in _completion_prompts(request)
        ]
        started = start_request(http_request)
        try:
            reject_unserved_fields(
                request.logprobs is not None, request.n, request.logit_bias
            )
            return await _respond(pipeline, request, gen_requests, started)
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
        gen_requests: list[GenAIRequest],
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
                    gen_requests[0],
                    request.model,
                    include_usage,
                    started,
                    min_chunk_tokens,
                )
            )
            return StreamingResponse(frames, media_type="text/event-stream")

        # A failed prompt cancels the others, and the group raises its error
        # alone; waiting, not awaiting each task, keeps the body from raising
        # it a second time.
        async with CancelGroup() as group:
            tasks = [
                group.create_task(_complete(pipeline, gen_request))
                for gen_request in gen_requests
            ]
            await asyncio.wait(tasks)
        completed = [task.result() for task in tasks]
        prompt_tokens = sum(c.prompt_tokens for c in completed)
        cached_tokens = sum(c.cached_tokens for c in completed)
        completion_tokens = sum(c.completion_tokens for c in completed)
        # One request records one TTFT and one ITL series, so they come from
        # the prompt whose first token arrived first.
        lead = min(
            (c for c in completed if c.first_token_at is not None),
            key=lambda c: c.first_token_at or 0.0,
            default=None,
        )
        finish_request(
            path="/v1/completions",
            started=started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            turn=None,
            first_token_at=lead.first_token_at if lead else None,
            chunk_times=lead.chunk_times if lead else [],
        )
        requested = gen_requests[0].text.num_tokens
        body = CreateCompletionResponse(
            id=f"cmpl-{uuid.uuid4().hex}",
            object="text_completion",
            created=int(time.time()),
            model=request.model,
            choices=[
                CompletionResponseChoice(
                    index=index,
                    text=c.text,
                    logprobs=Logprobs(
                        text_offset=None,
                        token_logprobs=[],
                        tokens=None,
                        top_logprobs=[],
                    ),
                    finish_reason=_finish_reason(
                        c.completion_tokens, requested, c.finish_reason
                    ),
                )
                for index, c in enumerate(completed)
            ],
            usage=_usage(prompt_tokens, cached_tokens, completion_tokens),
        )
        return Response(
            content=body.model_dump_json(), media_type="application/json"
        )

    return router


@dataclass
class _Completion:
    """One prompt's generated text, token counts and chunk times."""

    text: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Literal["stop", "length"] | None = None
    first_token_at: float | None = None
    chunk_times: list[float] = field(default_factory=list)


async def _complete(
    pipeline: GenAIInterface, request: GenAIRequest
) -> _Completion:
    """Generates one prompt's whole completion."""
    result = _Completion()
    async for chunk in pipeline.generate(request):
        if isinstance(chunk, GenAIStreamMetadata):
            result.cached_tokens = (
                chunk.cached_prompt_tokens or result.cached_tokens
            )
            result.finish_reason = chunk.finish_reason or result.finish_reason
            continue
        text = _text_of(chunk)
        result.text += text
        result.prompt_tokens = (
            getattr(chunk, "prompt_tokens", 0) or result.prompt_tokens
        )
        result.completion_tokens += getattr(chunk, "num_tokens", 0)
        if text:
            now = time.monotonic()
            if result.first_token_at is None:
                result.first_token_at = now
            else:
                result.chunk_times.append(now)
    return result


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
    cached_tokens = 0
    completion_tokens = 0
    first_token_at: float | None = None
    chunk_times: list[float] = []
    reported: Literal["stop", "length"] | None = None
    async for chunk in _coalesce(pipeline.generate(request), min_chunk_tokens):
        if isinstance(chunk, GenAIStreamMetadata):
            cached_tokens = chunk.cached_prompt_tokens or cached_tokens
            reported = chunk.finish_reason or reported
            continue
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
                        completion_tokens, request.text.num_tokens, reported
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
                usage=_usage(prompt_tokens, cached_tokens, completion_tokens),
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
