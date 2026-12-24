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
"""Response types, the exchange record and the errors of the endpoint client.

The accessors never raise on a body of the wrong shape. A server under test
can return anything, and a test must be able to observe that, so a field that
is missing or has the wrong type reads as ``None`` or as an empty list.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property


def _as_dict(value: object) -> dict[str, object] | None:
    return value if isinstance(value, dict) else None


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _first_choice(body: Mapping[str, object] | None) -> dict[str, object]:
    if body is None:
        return {}
    choices = _as_list(body.get("choices"))
    return (_as_dict(choices[0]) if choices else None) or {}


def _error_message(body: Mapping[str, object]) -> str | None:
    error = body.get("error")
    nested = _as_dict(error)
    if nested is not None:
        return _as_str(nested.get("message"))
    return _as_str(error) or _as_str(body.get("detail"))


@dataclass(frozen=True)
class Usage:
    """The token counts that the server reported for one request."""

    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    raw: Mapping[str, object]

    @classmethod
    def from_json(cls, value: object) -> Usage | None:
        """Builds a usage record from the ``usage`` field of a response.

        Args:
            value: The decoded ``usage`` field.

        Returns:
            The usage record, or ``None`` when the field is not an object.
        """
        raw = _as_dict(value)
        if raw is None:
            return None
        return cls(
            prompt_tokens=_as_int(raw.get("prompt_tokens")),
            completion_tokens=_as_int(raw.get("completion_tokens")),
            total_tokens=_as_int(raw.get("total_tokens")),
            raw=raw,
        )


@dataclass(frozen=True)
class ToolCall:
    """One tool call in a chat completion.

    ``arguments`` is the string the server sent. It is not parsed, because
    whether it parses is something a test observes.
    """

    id: str | None
    name: str | None
    arguments: str | None
    raw: Mapping[str, object]

    @classmethod
    def from_json(cls, value: object) -> ToolCall | None:
        """Builds a tool call from one entry of a ``tool_calls`` list.

        Args:
            value: The decoded entry.

        Returns:
            The tool call, or ``None`` when the entry is not an object.
        """
        raw = _as_dict(value)
        if raw is None:
            return None
        function = _as_dict(raw.get("function")) or {}
        return cls(
            id=_as_str(raw.get("id")),
            name=_as_str(function.get("name")),
            arguments=_as_str(function.get("arguments")),
            raw=raw,
        )


@dataclass(frozen=True)
class Response:
    """An HTTP response from the endpoint.

    A response whose status the request itself can cause, such as 400, 404 or
    422, is a normal value. The client raises on a response that says the
    endpoint failed or refused to serve.
    """

    status: int
    headers: Mapping[str, str]
    text: str
    elapsed_ms: float

    @property
    def ok(self) -> bool:
        """Whether the status is in the 2xx range."""
        return 200 <= self.status < 300

    def json(self) -> object:
        """Decodes the body as JSON.

        Returns:
            The decoded value.

        Raises:
            ValueError: If the body is not valid JSON.
        """
        return json.loads(self.text)

    @cached_property
    def body(self) -> dict[str, object] | None:
        """The decoded body, or ``None`` when it is not a JSON object."""
        try:
            return _as_dict(json.loads(self.text))
        except ValueError:
            return None

    @property
    def error_message(self) -> str | None:
        """The message of an error body, or ``None`` when there is none.

        Reads the OpenAI form ``{"error": {"message": ...}}``, a plain
        ``{"error": "..."}`` and the FastAPI form ``{"detail": "..."}``.
        """
        return None if self.body is None else _error_message(self.body)


@dataclass(frozen=True)
class ChatResponse(Response):
    """The response to a chat completion request that does not stream.

    The accessors read the first choice.
    """

    @property
    def choices(self) -> list[object]:
        """The ``choices`` list, or an empty list when it is missing."""
        return _as_list((self.body or {}).get("choices"))

    @property
    def message(self) -> dict[str, object]:
        """The message of the first choice, or an empty dict."""
        return _as_dict(_first_choice(self.body).get("message")) or {}

    @property
    def content(self) -> str | None:
        """The text content of the message."""
        return _as_str(self.message.get("content"))

    @property
    def reasoning_content(self) -> str | None:
        """The reasoning text of the message, under either common name."""
        return _as_str(self.message.get("reasoning_content")) or _as_str(
            self.message.get("reasoning")
        )

    @property
    def tool_calls(self) -> list[ToolCall]:
        """The tool calls of the message."""
        calls = map(
            ToolCall.from_json, _as_list(self.message.get("tool_calls"))
        )
        return [call for call in calls if call is not None]

    @property
    def finish_reason(self) -> str | None:
        """The finish reason of the first choice."""
        return _as_str(_first_choice(self.body).get("finish_reason"))

    @property
    def usage(self) -> Usage | None:
        """The usage that the server reported."""
        return Usage.from_json((self.body or {}).get("usage"))


@dataclass(frozen=True)
class StreamedChatResponse(Response):
    """The response to a chat completion request that streams.

    ``events`` holds the payload of every ``data:`` line in order, without
    the ``[DONE]`` marker. ``text`` holds every line the server sent. When the
    status is not 200 there are no events and ``text`` is the error body.

    The client returns a streamed response with status 200 only when the
    stream is complete: it ended with the marker and held no error event. A
    stream that is not complete is the ``response`` of a :class:`StreamError`.

    The accessors put the first choice back together from its deltas.
    """

    events: Sequence[str] = ()
    done: bool = False
    first_event_ms: float | None = None

    @cached_property
    def chunks(self) -> list[dict[str, object]]:
        """The events that decode to a JSON object, in order."""
        chunks = []
        for event in self.events:
            try:
                chunk = _as_dict(json.loads(event))
            except ValueError:
                continue
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    @cached_property
    def error_event(self) -> dict[str, object] | None:
        """The first event that reports an error, or ``None``.

        A server that fails after it sent the status line cannot change the
        status, so it sends an event with an ``error`` field.
        """
        return next(
            (chunk for chunk in self.chunks if chunk.get("error")), None
        )

    @property
    def error_message(self) -> str | None:
        """The message of the error body or of the error event."""
        if self.error_event is None:
            return super().error_message
        return _error_message(self.error_event)

    def _deltas(self) -> list[dict[str, object]]:
        deltas = (
            _as_dict(_first_choice(chunk).get("delta")) for chunk in self.chunks
        )
        return [delta for delta in deltas if delta is not None]

    def _joined(self, *keys: str) -> str | None:
        pieces = [
            piece
            for delta in self._deltas()
            for key in keys
            if (piece := _as_str(delta.get(key))) is not None
        ]
        return "".join(pieces) if pieces else None

    @property
    def content(self) -> str | None:
        """The text content, joined over all deltas."""
        return self._joined("content")

    @property
    def reasoning_content(self) -> str | None:
        """The reasoning text, joined over all deltas."""
        return self._joined("reasoning_content", "reasoning")

    @cached_property
    def tool_calls(self) -> list[ToolCall]:
        """The tool calls, with the fragments of each one merged.

        Fragments belong together when they carry the same ``index``. The
        argument strings are joined. Of every other field, the first value
        that is not empty is kept.
        """
        calls: dict[int, dict[str, object]] = {}
        functions: dict[int, dict[str, object]] = {}
        for delta in self._deltas():
            fragments = _as_list(delta.get("tool_calls"))
            for position, fragment in enumerate(fragments):
                raw = _as_dict(fragment)
                if raw is None:
                    continue
                index = _as_int(raw.get("index"))
                key = position if index is None else index
                call = calls.setdefault(key, {})
                function = functions.setdefault(key, {})
                for name, value in raw.items():
                    if name != "function" and not call.get(name):
                        call[name] = value
                for name, value in (
                    _as_dict(raw.get("function")) or {}
                ).items():
                    if name != "arguments":
                        if not function.get(name):
                            function[name] = value
                    elif isinstance(value, str):
                        joined = _as_str(function.get(name)) or ""
                        function[name] = joined + value
        return [
            ToolCall(
                id=_as_str(calls[key].get("id")),
                name=_as_str(functions[key].get("name")),
                arguments=_as_str(functions[key].get("arguments")),
                raw={**calls[key], "function": functions[key]},
            )
            for key in sorted(calls)
        ]

    @property
    def finish_reason(self) -> str | None:
        """The last finish reason that a chunk carried."""
        reasons = (
            _as_str(_first_choice(chunk).get("finish_reason"))
            for chunk in reversed(self.chunks)
        )
        return next((reason for reason in reasons if reason is not None), None)

    @property
    def usage(self) -> Usage | None:
        """The usage of the last chunk that reported one."""
        usages = (
            Usage.from_json(chunk.get("usage"))
            for chunk in reversed(self.chunks)
        )
        return next((usage for usage in usages if usage is not None), None)


@dataclass(frozen=True)
class HealthCheck:
    """The result of one health check.

    ``exchange`` is the record of the check's request. The client does not
    add it to its own list, which holds only what a test sent.
    """

    healthy: bool
    status: int | None
    detail: str
    elapsed_ms: float
    exchange: Exchange


@dataclass(frozen=True)
class Exchange:
    """A record of one request and what came back.

    The record holds no request headers, so it never holds the API key.
    ``request`` is decoded from the bytes that were sent, so a later change
    to the caller's objects does not change the record. A body that was not
    sent as JSON is kept as text. When the request failed, ``error`` names
    the failure and ``response_text`` holds whatever arrived before it.
    """

    method: str
    path: str
    request: object
    stream: bool
    status: int | None
    response_text: str
    elapsed_ms: float
    error: str | None = None


class EndpointError(Exception):
    """The endpoint gave no usable response.

    A test does not catch this error unless the failure is what it observes.
    Left uncaught, it marks the test as an error and not as a result.

    Args:
        message: What failed.
        exchange: The record of the failed request.
    """

    def __init__(self, message: str, exchange: Exchange) -> None:
        super().__init__(message)
        self.exchange = exchange


class ResponseError(EndpointError):
    """The endpoint answered, and the answer says that it failed.

    Args:
        message: What failed.
        exchange: The record of the failed request.
        response: The response that the endpoint sent.
    """

    def __init__(
        self, message: str, exchange: Exchange, response: Response
    ) -> None:
        super().__init__(message, exchange)
        self.response = response


class ServerError(ResponseError):
    """The endpoint answered with a 5xx status."""


class EndpointRefused(ResponseError):
    """The endpoint refused the request for a reason outside the request.

    The statuses are 401, 403, 408 and 429. They come from the credentials,
    the load or the timing, so they say nothing about how the model behaves.
    """


class ErrorBody(ResponseError):
    """A chat completion with status 200 held an error and not a result.

    A proxy in front of the engine can answer this way when the engine fails.
    """


class StreamError(ResponseError):
    """A stream with status 200 did not complete.

    The stream held an error event, or it ended without the ``[DONE]``
    marker. ``response`` holds what arrived.
    """

    response: StreamedChatResponse


class RequestTimeout(EndpointError):
    """The request passed its time limit, or a stream was idle for too long."""


class ConnectionFailed(EndpointError):
    """The connection could not be opened, or it broke before the end."""
