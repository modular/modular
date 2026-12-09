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
"""Expose a generative pipeline over the OpenAI chat-completions schema.

Owns the translation in both directions: an OpenAI request becomes a
:class:`GenAIRequest`, and the wrapped pipeline's chunks become OpenAI response
bytes. Nothing here knows how any particular model formats reasoning or tool
calls -- the wrapped pipeline has already turned that into typed chunks -- and
nothing above here knows about OpenAI, so the HTTP route is left with only the
FastAPI boilerplate. Everything here is pydantic-to-pydantic: no HTTP types
cross into this module.

The chunk stream is forwarded to an :class:`OpenAIChatFormatter` worker rather
than serialized inline, so the per-chunk JSON encoding runs on the CPU worker
pool instead of the API event loop, and never round-trips the orchestrator.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from typing import Any, Literal

from max.experimental.cascade.core import InvalidRequestError, pipeline_method
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAIChunk,
    GenAIInterface,
    GenAIRequest,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    TextGenOptions,
)
from max.experimental.cascade.interfaces.pipeline import CascadePipeline
from max.experimental.cascade.serve._request_metrics import ConversationTurn
from max.experimental.cascade.serve.openai_chat_formatter import (
    OpenAIChatFormatter,
)
from max.pipelines.lib.tool_parsing import maybe_name_from_tool
from max.serve.schemas.openai import CreateChatCompletionRequest


def _convert_stop(stop: str | Sequence[str] | None) -> list[str] | None:
    """Normalize the OpenAI ``stop`` field into a list of strings."""
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    return list(stop)


def _message_text(content: str | Sequence[Mapping[str, Any]]) -> str:
    """Flatten an OpenAI message content payload into plain text.

    Raises:
        ValueError: If the message carries a non-text content part. The route
            reports it as a ``400``.
    """
    if isinstance(content, str):
        return content

    text_parts: list[str] = []
    unsupported_types: list[str] = []
    for part in content:
        if part.get("type") == "text" and part.get("text") is not None:
            text_parts.append(part["text"])
        else:
            unsupported_types.append(part.get("type", "unknown"))

    if unsupported_types:
        raise ValueError(
            "Unsupported chat message content part types: "
            + ", ".join(sorted(set(unsupported_types)))
        )

    return "".join(text_parts)


def _message_parts(message: Mapping[str, Any]) -> list[GenAIChunk]:
    """Build a message's content parts, including a replayed tool history.

    An assistant turn that called tools carries ``tool_calls`` beside (often
    empty) content, and the ``tool`` turn that answers one carries
    ``tool_call_id``. Both reach the chat template, matching the standard
    server; dropping them makes the model re-call a tool it already called.
    """
    parts: list[GenAIChunk] = []
    content = message.get("content")
    if content:
        parts.append(GenAITextChunk(text=_message_text(content)))

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {})
            name = function.get("name")
            parts.append(
                GenAIToolCall(
                    index=index,
                    id=call.get("id"),
                    name=name if isinstance(name, str) else None,
                    arguments=arguments,
                )
            )
    return parts


def _convert_tools(
    request_tools: Sequence[Mapping[str, Any]],
) -> list[GenAITool]:
    """Convert the request's tool definitions into their generic form.

    Tools without a resolvable name are dropped, matching the MAX Serve route.
    """
    tools: list[GenAITool] = []
    for tool in request_tools:
        name = maybe_name_from_tool(tool)
        if not name:
            continue
        function = tool.get("function")
        parameters = None
        description = None
        if isinstance(function, dict):
            if isinstance(function.get("parameters"), dict):
                parameters = function["parameters"]
            if isinstance(function.get("description"), str):
                description = function["description"]
        strict = function.get("strict") if isinstance(function, dict) else None
        tools.append(
            GenAITool(
                name=name,
                description=description,
                parameters=parameters,
                strict=strict if isinstance(strict, bool) else None,
            )
        )
    return tools


def _response_format(
    request: CreateChatCompletionRequest,
    structured_output_enabled: bool,
    structured_output_unsupported: str | None = None,
) -> dict[str, object] | None:
    """Normalize the OpenAI response format to the worker's schema form.

    Matches the standard server: ``json_object`` becomes a permissive object
    schema, ``json_schema`` carries its schema, and either is refused unless
    ``--enable-structured-output`` was set.

    Raises:
        InvalidRequestError: If a schema format is requested without the
            flag, or the model worker cannot enforce one.
    """
    response_format = request.response_format
    if not response_format:
        return None
    kind = response_format.get("type")
    if kind not in ("json_object", "json_schema"):
        return None
    if not structured_output_enabled:
        raise InvalidRequestError(
            "response_format requires --enable-structured-output. Restart the "
            "server with --enable-structured-output to allow "
            "schema-constrained responses.",
            param="response_format",
        )
    if structured_output_unsupported is not None:
        raise InvalidRequestError(
            structured_output_unsupported, param="response_format"
        )
    if kind == "json_object":
        return {"type": "json_schema", "json_schema": {"type": "object"}}
    schema_param = response_format.get("json_schema") or {}
    schema = (
        schema_param.get("schema") if isinstance(schema_param, dict) else None
    )
    if isinstance(schema, bool):
        # Boolean JSON Schema: true accepts any value; false accepts none.
        schema = {} if schema else {"not": {}}
    return {"type": "json_schema", "json_schema": schema or {}}


def reject_unserved_fields(
    logprobs: bool, n: int | None, logit_bias: Mapping[str, int] | None
) -> None:
    """Refuses the OpenAI fields no cascade pipeline serves.

    Raises:
        ValueError: If the request asks for log probabilities, several
            choices, or a logit bias. Ignoring them would answer a different
            request than the client sent.
    """
    unserved = [
        name
        for name, requested in (
            ("logprobs", logprobs),
            ("n > 1", (n or 1) > 1),
            ("logit_bias", bool(logit_bias)),
        )
        if requested
    ]
    if unserved:
        raise ValueError(f"Cascade does not support {', '.join(unserved)}.")


def _tool_choice(
    request: CreateChatCompletionRequest, plans_constraints: bool
) -> Literal["auto", "none"]:
    """Maps ``tool_choice`` onto the choices cascade honors.

    A required or named choice is ``auto`` here: the pipeline that forces it
    reads it from :py:attr:`GenAIRequest.constraints_json`.

    Raises:
        InvalidRequestError: If it is ``required`` or names a tool and the
            pipeline does not plan its constraints. Nothing else in cascade
            forces a tool call, so either would act as ``auto``.
    """
    choice = request.tool_choice
    if choice == "none":
        return "none"
    if choice is None or choice == "auto" or plans_constraints:
        return "auto"
    raise InvalidRequestError(
        "Cascade does not support a required or named tool_choice for this "
        "model; use 'auto' or 'none'.",
        param="tool_choice",
    )


def _constraints_json(
    request: CreateChatCompletionRequest,
    request_tools: Sequence[Mapping[str, Any]],
) -> str:
    """The members a constraint plan reads, as the client sent them.

    Dumped from the validated dicts without sorting, so each schema keeps the
    property order the grammar enforces. The kwargs are the ones the prompt
    renders with, so the plan reads the reasoning setting the prompt holds.
    """
    members = {
        "tools": list(request_tools) or None,
        "tool_choice": request.tool_choice,
        "response_format": request.response_format,
        "parallel_tool_calls": request.parallel_tool_calls,
        "stop": request.stop,
        "chat_template_kwargs": request.resolved_chat_template_kwargs,
    }
    return json.dumps(
        {name: value for name, value in members.items() if value is not None}
    )


def _text_gen_options(
    request: CreateChatCompletionRequest,
    structured_output_enabled: bool,
    structured_output_unsupported: str | None = None,
) -> TextGenOptions:
    """Map the request's sampling fields onto :class:`TextGenOptions`.

    Passthrough fields share ``TextGenOptions``'s ``None`` defaults, so
    forwarding them verbatim leaves unset ones on the model default. Fields
    whose default differs from "unset" are only overridden when the client
    supplied a value.
    """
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
        stop=_convert_stop(request.stop),
        stop_token_ids=request.stop_token_ids,
        target_endpoint=request.target_endpoint,
        dkv_cache_hint=request.dkv_cache_hint,
        response_format=_response_format(
            request, structured_output_enabled, structured_output_unsupported
        ),
    )
    # ``max_completion_tokens`` supersedes the legacy ``max_tokens``.
    max_new_tokens = (
        request.max_completion_tokens
        if request.max_completion_tokens is not None
        else request.max_tokens
    )
    if max_new_tokens is not None:
        options.num_tokens = max_new_tokens
    if request.min_tokens is not None:
        options.min_new_tokens = request.min_tokens
    if request.temperature is not None:
        options.temperature = request.temperature
    return options


def to_gen_ai_request(
    request: CreateChatCompletionRequest,
    structured_output_enabled: bool,
    structured_output_unsupported: str | None = None,
    plans_constraints: bool = False,
) -> GenAIRequest:
    """Convert an OpenAI chat-completion request into a cascade request.

    Args:
        request: The client's request.
        structured_output_enabled: Whether ``--enable-structured-output``
            was set.
        structured_output_unsupported: Why the pipeline cannot enforce a
            ``response_format``, or ``None`` when it can.
        plans_constraints: Whether the pipeline plans the request's
            constraints itself, from the members this carries verbatim.

    Raises:
        ValueError: If the request carries content this schema cannot express,
            a ``response_format`` the model worker cannot enforce, or a field
            cascade does not serve.
    """
    reject_unserved_fields(
        bool(request.logprobs) or bool(request.top_logprobs),
        request.n,
        request.logit_bias,
    )
    request_tools = request.tools or []
    return GenAIRequest(
        messages=[
            ChatMessage(
                role=message.get("role", ""),
                content=_message_parts(message),
                tool_call_id=message.get("tool_call_id"),
            )
            for message in request.messages
        ],
        tools=_convert_tools(request_tools),
        tool_choice=_tool_choice(request, plans_constraints),
        chat_template_kwargs=request.resolved_chat_template_kwargs,
        constraints_json=(
            _constraints_json(request, request_tools)
            if plans_constraints
            else None
        ),
        text=_text_gen_options(
            request, structured_output_enabled, structured_output_unsupported
        ),
    )


class OpenAIChatCompletionPipeline(CascadePipeline):
    """Serve a generative pipeline over the OpenAI chat-completions schema."""

    def __init__(
        self,
        gen_ai: GenAIInterface,
        emit_reasoning_content: bool = False,
        min_chunk_tokens: int = 1,
        structured_output_enabled: bool = False,
        structured_output_unsupported: str | None = None,
        plans_constraints: bool = False,
    ) -> None:
        """Wrap *gen_ai*, adding a formatter worker for OpenAI chat responses.

        Args:
            gen_ai: An already-deployed pipeline to expose over OpenAI chat.
                :meth:`deploy` only brings up this wrapper's own formatter
                worker; ``gen_ai`` is deployed by whoever owns it.
            emit_reasoning_content: Server-wide reasoning field choice, fixed
                onto the formatter worker here.
            min_chunk_tokens: Minimum generated tokens coalesced into one
                streamed frame (``MAX_SERVE_STREAM_MIN_CHUNK_TOKENS``).
            structured_output_enabled: Whether the pipeline was served with
                ``--enable-structured-output``. Gates schema response formats,
                as the standard server does.
            structured_output_unsupported: Why the model worker cannot
                enforce a schema response format, or ``None`` when it can.
            plans_constraints: Whether *gen_ai* plans the request's
                constraints itself, which lets a required or named
                ``tool_choice`` through.
        """
        self.structured_output_enabled = structured_output_enabled
        self.structured_output_unsupported = structured_output_unsupported
        self.plans_constraints = plans_constraints
        self.gen_ai = gen_ai
        self.formatter = OpenAIChatFormatter(
            emit_reasoning_content, min_chunk_tokens
        )

    async def chat_completion_sse(
        self,
        request: CreateChatCompletionRequest,
        include_usage: bool = False,
        started: float = 0.0,
        turn: ConversationTurn = "first",
    ) -> AsyncIterator[bytes]:
        """Translate *request*, then open the stream of OpenAI SSE frames.

        Awaiting this does the translation and hands back a stream that has not
        started yet, so a request this schema cannot express still surfaces as a
        rejection rather than a truncated response body: by the time a caller
        starts forwarding frames, the response status is already committed.

        Splitting the translation out here is also what leaves room to move it
        onto a worker, once it grows work worth taking off the event loop (an
        ``image_url`` part that has to be fetched, say).

        Raises:
            ValueError: If the request carries content this schema cannot
                express.
        """
        req = to_gen_ai_request(
            request,
            self.structured_output_enabled,
            self.structured_output_unsupported,
            self.plans_constraints,
        )
        return self._sse_frames(
            req, request.model, include_usage, started, turn
        )

    @pipeline_method
    async def _sse_frames(
        self,
        req: GenAIRequest,
        model: str,
        include_usage: bool,
        started: float,
        turn: ConversationTurn,
    ) -> AsyncIterator[bytes]:
        """Stream OpenAI chat SSE frames, serializing on the worker pool.

        The wrapped pipeline's chunk handle flows straight into the formatter
        worker, so both run worker-to-worker inside this one pipeline scope and
        the orchestrator only forwards the finished byte frames.
        """
        chunks = await self.gen_ai._generate_iterator(req)
        async for frame in await self.formatter.format_stream(
            chunks,
            model,
            f"chatcmpl-{uuid.uuid4().hex}",
            int(time.time()),
            include_usage,
            req.text.num_tokens,
            "/v1/chat/completions",
            started,
            turn,
        ):
            yield frame

    @pipeline_method
    async def chat_completion(
        self,
        request: CreateChatCompletionRequest,
        started: float = 0.0,
        turn: ConversationTurn = "first",
    ) -> Awaitable[bytes]:
        """Translate *request* and serialize a non-streaming OpenAI response.

        Mirrors :meth:`chat_completion_sse` for the non-streaming case: the
        formatter collects the chunk stream and serializes the finished JSON
        body, so the orchestrator only forwards the finished bytes. No split is
        needed here -- the whole body is produced before the caller sees
        anything, so a translation failure is still reportable.

        Raises:
            ValueError: If the request carries content this schema cannot
                express.
        """
        req = to_gen_ai_request(
            request,
            self.structured_output_enabled,
            self.structured_output_unsupported,
            self.plans_constraints,
        )
        chunks = await self.gen_ai._generate_iterator(req)
        return await self.formatter.format_complete(
            chunks,
            request.model,
            f"chatcmpl-{uuid.uuid4().hex}",
            int(time.time()),
            req.text.num_tokens,
            "/v1/chat/completions",
            started,
            turn,
        )
