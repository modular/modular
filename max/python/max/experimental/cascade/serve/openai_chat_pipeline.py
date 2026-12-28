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

import asyncio
import io
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from typing import Any, Literal

from max.experimental.cascade.core import InvalidRequestError, pipeline_method
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAIChunk,
    GenAIImageChunk,
    GenAIInterface,
    GenAIRequest,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    Modality,
    TextGenOptions,
)
from max.experimental.cascade.interfaces.pipeline import CascadePipeline
from max.experimental.cascade.serve._request_metrics import ConversationTurn
from max.experimental.cascade.serve.openai_chat_formatter import (
    OpenAIChatFormatter,
)
from max.pipelines.context.exceptions import MediaDecodeError
from max.pipelines.lib.tokenizer import ALLOWED_IMAGE_FORMATS
from max.pipelines.lib.tool_parsing import maybe_name_from_tool
from max.serve.config import Settings
from max.serve.router._image_resolution import (
    make_media_ref,
    request_media_budget,
    resolve_image_from_url,
)
from max.serve.schemas.openai import CreateChatCompletionRequest
from PIL import Image, UnidentifiedImageError


def _convert_stop(stop: str | Sequence[str] | None) -> list[str] | None:
    """Normalize the OpenAI ``stop`` field into a list of strings."""
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    return list(stop)


def _content_parts(
    content: str | Sequence[Mapping[str, Any]],
) -> list[GenAIChunk]:
    """Build an OpenAI message content payload's text and image parts, in order.

    An image keeps its URL until :func:`_resolve_images` fetches it.

    Raises:
        ValueError: If the message carries a part other than text or an image.
            The route reports it as a ``400``.
    """
    if isinstance(content, str):
        return [GenAITextChunk(text=content)]

    parts: list[GenAIChunk] = []
    unsupported_types: list[str] = []
    for part in content:
        kind = part.get("type")
        image_url = part.get("image_url")
        if kind == "text" and part.get("text") is not None:
            parts.append(GenAITextChunk(text=part["text"]))
        elif (
            kind == "image_url"
            and isinstance(image_url, dict)
            and isinstance(image_url.get("url"), str)
        ):
            parts.append(GenAIImageChunk(url=image_url["url"]))
        else:
            unsupported_types.append(kind or "unknown")

    if unsupported_types:
        raise ValueError(
            "Unsupported chat message content part types: "
            + ", ".join(sorted(set(unsupported_types)))
        )

    return parts


async def _resolve_images(
    req: GenAIRequest, settings: Settings
) -> GenAIRequest:
    """Replace each image URL in *req* with the image's bytes.

    Fetches and checks as the standard server does, under one media budget for
    the whole request, but does not decode: the Mach engine decodes each image.

    Raises:
        InputError: If a URL is malformed or cannot be fetched, an image is not
            an allowed format, or the request's media, fetched or decoded, is
            over budget. The route reports it as a ``400``.
    """
    budget = request_media_budget(settings)

    async def resolve_part(part: GenAIChunk) -> GenAIChunk:
        if not isinstance(part, GenAIImageChunk) or part.url is None:
            return part
        data = await resolve_image_from_url(
            make_media_ref(part.url), settings, budget, media_kind="image"
        )
        return GenAIImageChunk(data=data)

    async def resolve(message: ChatMessage) -> ChatMessage:
        parts = await asyncio.gather(*map(resolve_part, message.content))
        return message.model_copy(update={"content": list(parts)})

    messages = await asyncio.gather(*map(resolve, req.messages))
    # The budget bounds decoded memory too. Mach allocates the pixels, so each
    # image is charged its decoded size from its header, as the standard server
    # charges an image it decodes, before Mach allocates them.
    for message in messages:
        for part in message.content:
            if isinstance(part, GenAIImageChunk) and part.data is not None:
                budget.charge(_decoded_size(part.data), "image")
    return req.model_copy(update={"messages": list(messages)})


def _decoded_size(data: bytes) -> int:
    """An image's decoded size in bytes, read from its header alone.

    Raises:
        MediaDecodeError: If *data* is not an image of an allowed format.
    """
    try:
        with Image.open(
            io.BytesIO(data), formats=ALLOWED_IMAGE_FORMATS
        ) as image:
            return image.width * image.height * len(image.getbands())
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as e:
        raise MediaDecodeError("invalid or unreadable image content") from e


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
        parts.extend(_content_parts(content))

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
        dkv_cache_hint=request.dkv_cache_hint,
        cache_salt=request.cache_salt,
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
        settings: Settings | None = None,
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
            settings: The server settings, for the minimum generated tokens
                coalesced into one streamed frame and for fetching images.
                ``None`` emits a frame per chunk and fetches with the default
                settings.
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
            emit_reasoning_content,
            settings.stream_min_chunk_tokens if settings is not None else 1,
        )
        self.settings = settings if settings is not None else Settings()

    async def _gen_ai_request(
        self, request: CreateChatCompletionRequest
    ) -> GenAIRequest:
        """Translate *request*, fetching its images.

        Raises:
            ValueError: If the request carries content this schema or the
                wrapped pipeline cannot take, a ``response_format`` the model
                worker cannot enforce, a field cascade does not serve, or an
                image that cannot be fetched.
        """
        req = to_gen_ai_request(
            request,
            self.structured_output_enabled,
            self.structured_output_unsupported,
            self.plans_constraints,
        )
        if not any(
            isinstance(part, GenAIImageChunk)
            for message in req.messages
            for part in message.content
        ):
            return req
        # Refused before fetching, so a text-only server fetches nothing on a
        # client's behalf.
        if Modality.IMAGE not in self.gen_ai.supported_input_modalities():
            raise InvalidRequestError(
                "This deployment takes no image_url content parts. If the "
                "model takes images, pass --legacy to serve them on the "
                "Python engine."
            )
        return await _resolve_images(req, self.settings)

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

        Raises:
            ValueError: If the request carries content this schema cannot
                express.
        """
        req = await self._gen_ai_request(request)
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
        req = await self._gen_ai_request(request)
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
