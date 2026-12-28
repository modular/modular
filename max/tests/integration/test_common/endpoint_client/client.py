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
"""An async client for tests that run against an OpenAI-compatible endpoint.

The client does not validate what it sends, because a test may send a request
that the server must reject. It knows nothing about pytest or baselines.
"""

from __future__ import annotations

import asyncio
import json
import ssl
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import TypeVar

import httpx
from test_common.endpoint_client.responses import (
    ChatResponse,
    ConnectionFailed,
    EndpointError,
    EndpointRefused,
    ErrorBody,
    Exchange,
    HealthCheck,
    RequestTimeout,
    Response,
    ResponseError,
    ServerError,
    StreamedChatResponse,
    StreamError,
)

CHAT_PATH = "/v1/chat/completions"

_DONE = "[DONE]"

# The credentials, the load or the timing cause these statuses, not the
# content of the request.
_REFUSED_STATUSES = frozenset({401, 403, 408, 429})

_ResponseT = TypeVar("_ResponseT", bound=Response)


@dataclass(frozen=True)
class _Call:
    """One request in progress and the list that gets its record."""

    method: str
    path: str
    body: bytes | None
    sent: object
    headers: Mapping[str, str]
    stream: bool
    log: list[Exchange]
    started: float = field(default_factory=time.perf_counter)

    @property
    def name(self) -> str:
        return f"{self.method} {self.path}"

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    def record(
        self,
        status: int | None,
        response_text: str,
        elapsed_ms: float,
        error: str | None = None,
    ) -> Exchange:
        exchange = Exchange(
            method=self.method,
            path=self.path,
            request=self.sent,
            stream=self.stream,
            status=status,
            response_text=response_text,
            elapsed_ms=elapsed_ms,
            error=error,
        )
        self.log.append(exchange)
        return exchange


@dataclass
class _Stream:
    """What has arrived of a stream so far."""

    lines: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    done: bool = False
    first_event_ms: float | None = None


def _fault(response: Response) -> tuple[type[ResponseError], str] | None:
    """Names the error for a response that says the endpoint failed."""
    if response.status >= 500:
        return ServerError, f"returned status {response.status}"
    if response.status in _REFUSED_STATUSES:
        return EndpointRefused, f"returned status {response.status}"
    if isinstance(response, StreamedChatResponse) and response.status == 200:
        if response.error_event is not None:
            detail = response.error_message or json.dumps(response.error_event)
            return StreamError, f"sent an error event in the stream: {detail}"
        if not response.done:
            return StreamError, f"ended the stream without the {_DONE} marker"
    if isinstance(response, ChatResponse) and response.status == 200:
        if response.body is not None and response.body.get("error"):
            detail = response.error_message or response.text[:200]
            return (
                ErrorBody,
                f"returned status 200 with an error body: {detail}",
            )
    return None


class EndpointClient:
    """Sends requests to an OpenAI-compatible endpoint and records each one.

    A response comes back as a value when the request itself can cause its
    status, such as 400, 404 or 422, so a test can observe a rejection. Every
    other failure raises an
    :class:`~test_common.endpoint_client.responses.EndpointError`, because it
    says that the endpoint failed and not how the model behaves:

    - a 5xx status,
    - a 401, 403, 408 or 429 status,
    - a request that passes its time limit,
    - a connection that fails or breaks,
    - a stream with status 200 that holds an error event or ends without the
      ``[DONE]`` marker,
    - a chat completion with status 200 whose body holds an ``error`` field.

    Every request adds one
    :class:`~test_common.endpoint_client.responses.Exchange` to
    ``exchanges``, also when it fails or is cancelled. A health check does
    not: its record is in its result. The client never empties the list, so
    it is the history of everything that the client sent.

    A client belongs to the event loop that first uses it, because its open
    connections do. Open a new client in each loop. A call from another loop
    can fail with a ``RuntimeError`` that is not an ``EndpointError`` and
    leaves no record.

    Args:
        base_url: The root of the server, with or without a trailing ``/v1``.
        model: The model name that :meth:`chat` and :meth:`chat_stream` send
            unless a call gives its own.
        api_key: The key for the ``Authorization`` header, if the server
            needs one.
        timeout: The longest time in seconds for one request, from its start
            to the last byte of the response.
        idle_timeout: The longest wait in seconds for a stream to start or to
            send its next bytes. A request that does not stream sends nothing
            until it is complete, so only ``timeout`` limits it.
        trust_env: Whether to read proxy and certificate settings from the
            environment, such as ``HTTPS_PROXY`` and ``SSL_CERT_FILE``. By
            default the client connects straight to ``base_url``, so a result
            does not depend on the machine that runs the test.
        verify: How to verify the server certificate: ``True`` for the
            default trust store, the path of a CA bundle, an
            ``ssl.SSLContext``, or ``False`` for no verification.
        transport: An ``httpx`` transport that replaces the network, for
            tests of code that uses the client.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        idle_timeout: float = 120.0,
        trust_env: bool = False,
        verify: bool | str | ssl.SSLContext = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.exchanges: list[Exchange] = []
        self._timeout = timeout
        self._idle_timeout = idle_timeout
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/").removesuffix("/v1"),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=idle_timeout,
            transport=transport,
            trust_env=trust_env,
            verify=verify,
        )

    async def __aenter__(self) -> EndpointClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Closes the connections to the endpoint."""
        await self._http.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: object = None,
        content: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> Response:
        """Sends one request and returns the whole response.

        Args:
            method: The HTTP method.
            path: The path under the server root, such as ``/v1/models``.
            json: The value to send as the JSON body, if any. It is not
                validated.
            content: A body to send as it is, for a request that is not
                valid JSON. The caller sets its ``Content-Type`` in
                ``headers``.
            headers: Extra request headers.
            timeout: A time limit in seconds for this request only.

        Returns:
            The response, when the request itself can cause its status.

        Raises:
            ValueError: If both ``json`` and ``content`` are given.
            EndpointError: If the endpoint fails. The class docstring lists
                the cases.
        """
        if json is not None and content is not None:
            raise ValueError("request() takes json or content, not both")
        call = self._call(
            method, path, payload=json, content=content, headers=headers
        )
        return await self._send(Response, call, self._total(timeout))

    async def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        model: str | None = None,
        timeout: float | None = None,
        **params: object,
    ) -> ChatResponse:
        """Requests a chat completion without streaming.

        Args:
            messages: The conversation, in the chat completions format.
            model: A model name for this request only.
            timeout: A time limit in seconds for this request only.
            **params: Further fields of the request body, such as ``tools``
                or ``max_tokens``. They are sent as given.

        Returns:
            The response, when the request itself can cause its status.

        Raises:
            ValueError: If ``params`` holds ``stream``.
            EndpointError: If the endpoint fails. The class docstring lists
                the cases.
        """
        if "stream" in params:
            raise ValueError(
                "chat() does not stream: use chat_stream(), or request() to"
                " send a stream field of your own"
            )
        payload = {
            "model": self.model if model is None else model,
            "messages": messages,
            **params,
        }
        call = self._call("POST", CHAT_PATH, payload=payload)
        return await self._send(ChatResponse, call, self._total(timeout))

    async def chat_stream(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        model: str | None = None,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        **params: object,
    ) -> StreamedChatResponse:
        """Requests a streamed chat completion and reads it to the end.

        Each ``data:`` line is one event, up to the ``[DONE]`` marker. Lines
        after the marker are kept in ``text`` and are not events.

        Args:
            messages: The conversation, in the chat completions format.
            model: A model name for this request only.
            timeout: A time limit in seconds for this whole stream only.
            idle_timeout: A limit in seconds for this stream only on the wait
                for the stream to start or to send its next bytes.
            **params: Further fields of the request body. They are sent as
                given, so a test that needs usage in the stream passes
                ``stream_options`` itself.

        Returns:
            A complete stream, or a rejection: a response with a status other
            than 200 and no events.

        Raises:
            ValueError: If ``params`` holds ``stream``.
            StreamError: If a stream with status 200 holds an error event or
                ends without the ``[DONE]`` marker. Its ``response`` holds
                what arrived.
            EndpointError: If the endpoint fails in another way. The class
                docstring lists the cases.
        """
        if "stream" in params:
            raise ValueError(
                "chat_stream() always streams: use request() to send a"
                " stream field of your own"
            )
        payload = {
            "model": self.model if model is None else model,
            "messages": messages,
            **params,
            "stream": True,
        }
        call = self._call("POST", CHAT_PATH, payload=payload, stream=True)
        idle = self._idle_timeout if idle_timeout is None else idle_timeout
        stream = _Stream()
        try:
            await asyncio.wait_for(
                self._read_stream(call, stream, idle), self._total(timeout)
            )
        except asyncio.CancelledError:
            self._cancelled(call, stream.status, stream.lines)
            raise
        except (httpx.RequestError, asyncio.TimeoutError) as error:
            # After the marker the stream is complete, so a server that
            # stalls or breaks the connection there did not fail the request.
            if not stream.done:
                raise self._failure(
                    call, error, stream.status, stream.lines
                ) from error

        assert stream.status is not None
        response = StreamedChatResponse(
            status=stream.status,
            headers=stream.headers,
            text="\n".join(stream.lines),
            elapsed_ms=call.elapsed_ms(),
            events=tuple(stream.events),
            done=stream.done,
            first_event_ms=stream.first_event_ms,
        )
        return self._finish(call, response)

    async def health_check(self, *, timeout: float = 30.0) -> HealthCheck:
        """Checks that the endpoint still completes a one-token chat request.

        Args:
            timeout: A time limit in seconds for the check.

        Returns:
            The result. A failure of any kind is a result and not an
            exception.
        """
        log: list[Exchange] = []
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
        }
        call = self._call("POST", CHAT_PATH, payload=payload, log=log)
        try:
            response = await self._send(ChatResponse, call, timeout)
        except EndpointError as error:
            return HealthCheck(
                healthy=False,
                status=error.exchange.status,
                detail=str(error),
                elapsed_ms=error.exchange.elapsed_ms,
                exchange=error.exchange,
            )
        if response.status != 200:
            detail = (
                response.error_message
                or response.text[:200]
                or f"the response has status {response.status}"
            )
        elif not response.choices:
            detail = "the response has no choices"
        else:
            detail = ""
        return HealthCheck(
            healthy=response.status == 200 and bool(response.choices),
            status=response.status,
            detail=detail,
            elapsed_ms=response.elapsed_ms,
            exchange=log[0],
        )

    async def _read_stream(
        self, call: _Call, stream: _Stream, idle: float
    ) -> None:
        async with self._http.stream(
            call.method,
            call.path,
            content=call.body,
            headers=call.headers,
            timeout=httpx.Timeout(idle),
        ) as raw:
            stream.status = raw.status_code
            stream.headers = dict(raw.headers)
            # The loop reads to the end and does not stop at the marker.
            # Leaving it early abandons the reader that httpx has open.
            async for line in raw.aiter_lines():
                stream.lines.append(line)
                if (
                    stream.done
                    or stream.status != 200
                    or not line.startswith("data:")
                ):
                    continue
                event = line.removeprefix("data:").strip()
                if event == _DONE:
                    stream.done = True
                    continue
                if stream.first_event_ms is None:
                    stream.first_event_ms = call.elapsed_ms()
                stream.events.append(event)

    def _total(self, timeout: float | None) -> float:
        return self._timeout if timeout is None else timeout

    def _call(
        self,
        method: str,
        path: str,
        *,
        payload: object = None,
        content: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        stream: bool = False,
        log: list[Exchange] | None = None,
    ) -> _Call:
        sent_headers = dict(headers or {})
        body: bytes | None = None
        sent: object = None
        if payload is not None:
            # The client encodes the body itself. The record is then decoded
            # from the bytes that go out, and what goes out for a value such
            # as NaN does not change with the httpx version.
            body = json.dumps(payload).encode()
            sent = json.loads(body)
            if not any(name.lower() == "content-type" for name in sent_headers):
                sent_headers["Content-Type"] = "application/json"
        elif content is not None:
            body = content.encode() if isinstance(content, str) else content
            sent = body.decode(errors="replace")
        return _Call(
            method=method,
            path=path,
            body=body,
            sent=sent,
            headers=sent_headers,
            stream=stream,
            log=self.exchanges if log is None else log,
        )

    async def _send(
        self, kind: type[_ResponseT], call: _Call, total: float
    ) -> _ResponseT:
        try:
            raw = await asyncio.wait_for(
                self._http.request(
                    call.method,
                    call.path,
                    content=call.body,
                    headers=call.headers,
                    timeout=httpx.Timeout(total),
                ),
                total,
            )
        except asyncio.CancelledError:
            self._cancelled(call)
            raise
        except (httpx.RequestError, asyncio.TimeoutError) as error:
            raise self._failure(call, error) from error
        response = kind(
            status=raw.status_code,
            headers=dict(raw.headers),
            text=raw.text,
            elapsed_ms=call.elapsed_ms(),
        )
        return self._finish(call, response)

    def _finish(self, call: _Call, response: _ResponseT) -> _ResponseT:
        fault = _fault(response)
        if fault is None:
            call.record(response.status, response.text, response.elapsed_ms)
            return response
        kind, reason = fault
        message = f"{call.name} {reason}"
        exchange = call.record(
            response.status, response.text, response.elapsed_ms, message
        )
        raise kind(message, exchange, response)

    def _failure(
        self,
        call: _Call,
        error: httpx.RequestError | asyncio.TimeoutError,
        status: int | None = None,
        lines: Sequence[str] = (),
    ) -> EndpointError:
        elapsed_ms = call.elapsed_ms()
        timed_out = isinstance(
            error, (httpx.TimeoutException, asyncio.TimeoutError)
        )
        reason = (
            f"timed out after {elapsed_ms / 1000:.1f}s"
            if timed_out
            else f"failed: {type(error).__name__}: {error}"
        )
        message = f"{call.name} {reason}"
        exchange = call.record(status, "\n".join(lines), elapsed_ms, message)
        kind = RequestTimeout if timed_out else ConnectionFailed
        return kind(message, exchange)

    def _cancelled(
        self, call: _Call, status: int | None = None, lines: Sequence[str] = ()
    ) -> None:
        # A caller that cancels a request still needs the record of it.
        elapsed_ms = call.elapsed_ms()
        message = f"{call.name} was cancelled after {elapsed_ms / 1000:.1f}s"
        call.record(status, "\n".join(lines), elapsed_ms, message)
