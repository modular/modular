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
"""Serialize cascade generative-AI chunks as OpenAI chat responses.

Handles both the streaming (SSE frames) and non-streaming (single JSON body)
shapes. The pipeline has already split the model's output into typed chunks, so
all that happens here is a mapping onto OpenAI's wire schema -- plus the
``model_dump_json`` that mapping implies, which is why it runs on a worker.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterable, AsyncIterator
from typing import Literal

from max.experimental.cascade.core import Worker, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIReasoningChunk,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAIToolCall,
)
from max.experimental.cascade.serve._request_metrics import (
    ConversationTurn,
    finish_request,
)
from max.serve.schemas.openai import (
    ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallFunction,
    ChatCompletionResponseChoice,
    ChatCompletionResponseMessage,
    ChatCompletionStreamResponseChoice,
    ChatCompletionStreamResponseDelta,
    CompletionUsage,
    CreateChatCompletionResponse,
    CreateChatCompletionStreamResponse,
)
from openai.types.chat.chat_completion import ChoiceLogprobs
from openai.types.chat.chat_completion_chunk import (
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCallUnion,
)
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)

# OpenAI's chat-completion ``finish_reason`` value set.
FinishReason = Literal[
    "stop", "length", "tool_calls", "content_filter", "function_call"
]

# Terminal frame of an OpenAI streaming response. Pre-encoded because it never
# varies per request.
DONE_SSE: bytes = b"data: [DONE]\n\n"


def _finish_reason(
    saw_tool_call: bool,
    completion_tokens: int,
    requested_tokens: int | None,
    reported: Literal["stop", "length"] | None,
) -> FinishReason:
    """Report the same terminal reason the standard server derives.

    The model worker's *reported* reason wins. Without one, a response that
    consumed its whole token budget stopped for ``length``, and anything
    shorter for ``stop``. A tool call turns ``stop`` into ``tool_calls`` but
    leaves ``length``, so a client can tell a call cut off by the budget.
    """
    reason = reported or (
        "length"
        if requested_tokens and completion_tokens >= requested_tokens
        else "stop"
    )
    if reason == "stop" and saw_tool_call:
        return "tool_calls"
    return reason


def _usage(
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
) -> CompletionUsage:
    """Build the OpenAI usage block for a finished response."""
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=reasoning_tokens
        ),
    )


def _usage_frame(
    usage: CompletionUsage,
    model: str,
    request_id: str,
    created: int,
) -> bytes:
    """Wrap a final usage block in a choice-less chat-completion frame."""
    chunk = CreateChatCompletionStreamResponse(
        id=request_id,
        created=created,
        model=model,
        object="chat.completion.chunk",
        choices=[],
        usage=usage,
    )
    return b"data: " + chunk.model_dump_json().encode("utf-8") + b"\n\n"


def _frame(
    delta: ChatCompletionStreamResponseDelta,
    model: str,
    request_id: str,
    created: int,
    finish_reason: FinishReason | None,
) -> bytes:
    r"""Wrap one delta in a ``data: {json}\n\n`` chat-completion SSE frame."""
    chunk = CreateChatCompletionStreamResponse(
        id=request_id,
        created=created,
        model=model,
        object="chat.completion.chunk",
        choices=[
            ChatCompletionStreamResponseChoice(
                index=0, delta=delta, finish_reason=finish_reason
            )
        ],
    )
    return b"data: " + chunk.model_dump_json().encode("utf-8") + b"\n\n"


def _reasoning_delta(
    text: str, emit_reasoning_content: bool
) -> ChatCompletionStreamResponseDelta:
    """Put reasoning under the field this server is configured to emit.

    ``reasoning_content`` is the vLLM/SGLang/DeepSeek alias; ``reasoning`` is
    the OpenAI Responses naming and the default. Split into two explicit
    constructions (rather than ``**{field: ...}``) to keep the delta's typed
    shape.
    """
    if emit_reasoning_content:
        return ChatCompletionStreamResponseDelta(reasoning_content=text)
    return ChatCompletionStreamResponseDelta(reasoning=text)


def _tool_call_delta(call: GenAIToolCall) -> ChoiceDeltaToolCall:
    """Map a tool-call chunk onto the OpenAI streaming shape.

    The opener carries ``id`` + ``type`` + ``function.name``; later fragments
    carry only the ``function.arguments`` diff at the same index.
    """
    function = None
    if call.name is not None or call.arguments is not None:
        function = ChoiceDeltaToolCallFunction(
            name=call.name, arguments=call.arguments
        )
    return ChoiceDeltaToolCall(
        index=call.index,
        id=call.id,
        type="function" if call.id is not None else None,
        function=function,
    )


def chunk_to_delta(
    chunk: GenAIChunk, emit_reasoning_content: bool
) -> ChatCompletionStreamResponseDelta:
    """Map one chunk onto an OpenAI streaming delta.

    Raises:
        ValueError: If the chunk is of a kind OpenAI chat cannot represent.
    """
    if isinstance(chunk, GenAITextChunk):
        return ChatCompletionStreamResponseDelta(content=chunk.text)
    if isinstance(chunk, GenAIReasoningChunk):
        return _reasoning_delta(chunk.text, emit_reasoning_content)
    if isinstance(chunk, GenAIToolCall):
        return ChatCompletionStreamResponseDelta(
            tool_calls=[_tool_call_delta(chunk)]
        )
    raise ValueError(
        f"OpenAI chat completions cannot represent a {chunk.type!r} chunk; "
        "use a route whose schema supports it."
    )


async def _coalesce(
    chunk_iter: AsyncIterable[GenAIChunk], min_tokens: int
) -> AsyncIterator[GenAIChunk]:
    """Merge adjacent text chunks until ``min_tokens`` accumulate.

    Matches ``MAX_SERVE_STREAM_MIN_CHUNK_TOKENS`` on the standard server, which
    coalesces scheduler responses so a client sees fewer, larger frames. Token
    counts and prompt tokens are summed onto the merged chunk, so usage and the
    token-rate metrics stay exact. A non-text chunk flushes first, preserving
    order.
    """
    if min_tokens <= 1:
        async for chunk in chunk_iter:
            yield chunk
        return

    text = ""
    tokens = 0
    prompt_tokens = 0

    def merged() -> GenAITextChunk:
        return GenAITextChunk(
            text=text, num_tokens=tokens, prompt_tokens=prompt_tokens
        )

    async for chunk in chunk_iter:
        if isinstance(chunk, GenAITextChunk):
            text += chunk.text
            tokens += chunk.num_tokens
            prompt_tokens = chunk.prompt_tokens or prompt_tokens
            if tokens >= min_tokens and text:
                yield merged()
                text, tokens = "", 0
            continue
        if text or tokens:
            yield merged()
            text, tokens = "", 0
        yield chunk
    if text or tokens:
        yield merged()


class _ChatAccumulator:
    """Collect a chunk stream into the parts of a non-streaming response."""

    def __init__(self) -> None:
        self.text = ""
        self.reasoning = ""
        # Tool calls arrive as fragments keyed by index; arguments concatenate.
        self._calls: dict[int, ChatCompletionMessageToolCall] = {}

    def add(self, chunk: GenAIChunk) -> None:
        if isinstance(chunk, GenAITextChunk):
            self.text += chunk.text
        elif isinstance(chunk, GenAIReasoningChunk):
            self.reasoning += chunk.text
        elif isinstance(chunk, GenAIToolCall):
            self._add_tool_call(chunk)
        else:
            raise ValueError(
                f"OpenAI chat completions cannot represent a {chunk.type!r} "
                "chunk; use a route whose schema supports it."
            )

    def _add_tool_call(self, chunk: GenAIToolCall) -> None:
        call = self._calls.get(chunk.index)
        if call is None:
            call = ChatCompletionMessageToolCall(
                id=chunk.id or "",
                type="function",
                function=ChatCompletionMessageToolCallFunction(
                    name=chunk.name or "", arguments=""
                ),
            )
            self._calls[chunk.index] = call
        if chunk.id is not None:
            call.id = chunk.id
        if chunk.name is not None:
            call.function.name = chunk.name
        if chunk.arguments is not None:
            call.function.arguments += chunk.arguments

    @property
    def tool_calls(self) -> list[ChatCompletionMessageToolCallUnion]:
        return [self._calls[index] for index in sorted(self._calls)]

    def message(
        self, emit_reasoning_content: bool
    ) -> ChatCompletionResponseMessage:
        """Assemble the assistant message this stream added up to."""
        # Empty content is "", not null, as the standard server returns it:
        # clients that read content without a null check break otherwise.
        message = ChatCompletionResponseMessage(
            role="assistant", content=self.text, refusal=""
        )
        if self.reasoning:
            field = (
                "reasoning_content" if emit_reasoning_content else "reasoning"
            )
            setattr(message, field, self.reasoning)
        if self._calls:
            message.tool_calls = self.tool_calls
        return message


class OpenAIChatFormatter(Worker):
    """Serialize a chunk stream as OpenAI chat completions (stream + complete).

    OpenAI serialization runs a pydantic ``model_dump_json`` -- per chunk on the
    streaming hot path, or once for a non-streaming body -- which would
    otherwise execute on the single GIL-bound API event loop. Running it in a
    CPU worker moves that cost onto the round-robin worker pool, so it
    parallelizes across concurrent requests and stops pacing the decode stream.
    Both entry points chain after the pipeline's parser so chunks flow
    worker-to-worker; the API process only forwards finished bytes.
    """

    def __init__(
        self,
        emit_reasoning_content: bool = False,
        min_chunk_tokens: int = 1,
    ) -> None:
        """Build the formatter.

        Args:
            emit_reasoning_content: Emit a thinking model's chain-of-thought
                under ``reasoning_content`` (the vLLM/SGLang/DeepSeek alias)
                rather than ``reasoning`` (the OpenAI Responses naming, and the
                default). A server-wide choice, so it is fixed here rather than
                travelling with each request.
            min_chunk_tokens: Minimum generated tokens merged into one
                streamed frame, from ``MAX_SERVE_STREAM_MIN_CHUNK_TOKENS``.
        """
        super().__init__(deploy_hints=["cpu"])
        self.emit_reasoning_content = emit_reasoning_content
        self.min_chunk_tokens = min_chunk_tokens

    @worker_method()
    async def format_stream(
        self,
        chunk_iter: AsyncIterable[GenAIChunk],
        model: str,
        request_id: str,
        created: int,
        include_usage: bool,
        requested_tokens: int | None,
        route_path: str,
        started: float,
        turn: ConversationTurn,
    ) -> AsyncIterator[bytes]:
        """Forward a chunk stream as OpenAI SSE frame bytes.

        When *include_usage* is set, the terminal frame carries the token
        counts the stream accumulated, as OpenAI's ``stream_options`` asks.
        *route_path*, *started*, and *turn* feed the request-level metrics the
        standard server records around its own stream.
        """
        first_token_at: float | None = None
        chunk_times: list[float] = []
        # OpenAI names the speaker on the stream's first delta only.
        role: Literal["assistant"] | None = "assistant"
        saw_tool_call = False
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        reported: Literal["stop", "length"] | None = None
        async for chunk in _coalesce(chunk_iter, self.min_chunk_tokens):
            if isinstance(chunk, GenAIStreamMetadata):
                cached_tokens = chunk.cached_prompt_tokens or cached_tokens
                reported = chunk.finish_reason or reported
                continue
            saw_tool_call |= isinstance(chunk, GenAIToolCall)
            prompt_tokens = getattr(chunk, "prompt_tokens", 0) or prompt_tokens
            completion_tokens += getattr(chunk, "num_tokens", 0)
            if isinstance(chunk, GenAIReasoningChunk):
                reasoning_tokens += chunk.num_tokens
            content = getattr(chunk, "text", "")
            if content:
                now = time.monotonic()
                if first_token_at is None:
                    first_token_at = now
                else:
                    chunk_times.append(now)
            # A text-free chunk carries only a token count, which usage reads
            # off the chunk stream; there is no delta to send for it.
            if (
                isinstance(chunk, (GenAITextChunk, GenAIReasoningChunk))
                and not chunk.text
            ):
                continue
            delta = chunk_to_delta(chunk, self.emit_reasoning_content)
            delta.role = role
            role = None
            yield _frame(delta, model, request_id, created, None)
        yield _frame(
            ChatCompletionStreamResponseDelta(role=role),
            model,
            request_id,
            created,
            _finish_reason(
                saw_tool_call, completion_tokens, requested_tokens, reported
            ),
        )
        if include_usage:
            yield _usage_frame(
                _usage(
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    reasoning_tokens,
                ),
                model,
                request_id,
                created,
            )
        finish_request(
            path=route_path,
            started=started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            turn=turn,
            first_token_at=first_token_at,
            chunk_times=chunk_times,
        )
        yield DONE_SSE

    @worker_method()
    async def format_complete(
        self,
        chunk_iter: AsyncIterable[GenAIChunk],
        model: str,
        request_id: str,
        created: int,
        requested_tokens: int | None,
        route_path: str,
        started: float,
        turn: ConversationTurn,
    ) -> bytes:
        """Collect a chunk stream and serialize the OpenAI chat JSON body."""
        accumulator = _ChatAccumulator()
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        reported: Literal["stop", "length"] | None = None
        async for chunk in chunk_iter:
            if isinstance(chunk, GenAIStreamMetadata):
                cached_tokens = chunk.cached_prompt_tokens or cached_tokens
                reported = chunk.finish_reason or reported
                continue
            prompt_tokens = getattr(chunk, "prompt_tokens", 0) or prompt_tokens
            completion_tokens += getattr(chunk, "num_tokens", 0)
            if isinstance(chunk, GenAIReasoningChunk):
                reasoning_tokens += chunk.num_tokens
            accumulator.add(chunk)
        finish_request(
            path=route_path,
            started=started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            turn=turn,
            first_token_at=None,
            chunk_times=[],
        )
        response = CreateChatCompletionResponse(
            id=request_id,
            created=created,
            model=model,
            object="chat.completion",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=accumulator.message(self.emit_reasoning_content),
                    finish_reason=_finish_reason(
                        bool(accumulator.tool_calls),
                        completion_tokens,
                        requested_tokens,
                        reported,
                    ),
                    logprobs=ChoiceLogprobs(content=[], refusal=[]),
                )
            ],
            usage=_usage(
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                reasoning_tokens,
            ),
        )
        return response.model_dump_json().encode("utf-8")
