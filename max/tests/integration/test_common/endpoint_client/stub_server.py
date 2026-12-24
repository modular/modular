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
"""A scripted HTTP server that stands in for an inference endpoint in tests.

The server listens on a real local socket, so a test exercises the same
network path as a run against an endpoint, including a server that hangs or
drops the connection.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from traceback import print_exception
from types import TracebackType

# A hung request ends when the server stops. This bound only keeps a handler
# thread from outliving a test that forgot to stop the server.
_HANG_LIMIT_SECONDS = 60.0


@dataclass(frozen=True)
class StubRequest:
    """A request that the server received.

    The header names are in lower case.
    """

    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> object:
        """Decodes the request body as JSON."""
        return json.loads(self.body)


@dataclass(frozen=True)
class JsonReply:
    """Answers with a JSON body."""

    body: object
    status: int = 200


@dataclass(frozen=True)
class TextReply:
    """Answers with a body that is not JSON."""

    text: str
    status: int = 200
    content_type: str = "text/plain"


@dataclass(frozen=True)
class SseReply:
    """Answers with a stream of server-sent events.

    Args:
        events: The payload of each ``data:`` line.
        done: Whether to end the stream with the ``[DONE]`` marker.
        drop_after: The number of events after which the server breaks the
            connection, without ending the stream. The ``[DONE]`` marker
            counts as an event.
        split: Whether to send each event in two writes, to exercise a
            reader that sees half an event.
        interval: The wait in seconds before each event, for a stream that
            keeps sending and takes long in total.
    """

    events: Sequence[str]
    done: bool = True
    drop_after: int | None = None
    split: bool = False
    interval: float = 0.0


@dataclass(frozen=True)
class Hang:
    """Reads the request and never answers."""


@dataclass(frozen=True)
class Drop:
    """Reads the request and closes the connection without an answer."""


Reply = JsonReply | TextReply | SseReply | Hang | Drop


def chat_completion(
    content: str | None = "ok",
    *,
    tool_calls: Sequence[object] | None = None,
    finish_reason: str = "stop",
    usage: object = None,
) -> dict[str, object]:
    """Builds the body of a chat completion response.

    Args:
        content: The text content of the message.
        tool_calls: The tool calls of the message, if any.
        finish_reason: The finish reason of the choice.
        usage: The ``usage`` field, if any.

    Returns:
        The response body.
    """
    message: dict[str, object] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = list(tool_calls)
    body: dict[str, object] = {
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def chat_chunk(
    delta: object = None,
    *,
    finish_reason: str | None = None,
    usage: object = None,
) -> str:
    """Builds one event of a streamed chat completion.

    Args:
        delta: The ``delta`` of the first choice. Without one, the chunk has
            no choices, like a chunk that only carries usage.
        finish_reason: The finish reason of the choice.
        usage: The ``usage`` field, if any.

    Returns:
        The event payload as a JSON string.
    """
    chunk: dict[str, object] = {"object": "chat.completion.chunk"}
    chunk["choices"] = (
        []
        if delta is None
        else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    )
    if usage is not None:
        chunk["usage"] = usage
    return json.dumps(chunk)


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
    ) -> None:
        super().__init__(address, handler)
        self.faults: list[BaseException] = []

    def record(self, error: BaseException) -> None:
        """Keeps and prints an exception that is a mistake in a test.

        The client sees only a broken connection, so the cause would be
        lost without this.
        """
        self.faults.append(error)
        print_exception(error, file=sys.stderr)

    def handle_error(self, request: object, client_address: object) -> None:
        error = sys.exc_info()[1]
        # An OSError here is from a read or a write of the handler on a
        # connection that the client left, for example after its time limit.
        # That is not a fault of a test. A reply that breaks the connection
        # raises nothing, and an exception of a responder does not come
        # here, whatever its type.
        if error is not None and not isinstance(error, OSError):
            self.record(error)


class StubServer:
    """Serves scripted replies on a local port and records the requests.

    Each request takes the next reply from the queue. With an empty queue it
    gets ``default``, which starts as a valid chat completion, so a health
    check passes unless a test scripts otherwise.

    .. code-block:: python

        with StubServer() as server:
            server.enqueue(JsonReply({"error": "bad"}, status=400))
            ...  # Point a client at server.url.
            assert server.requests[0].path == "/v1/chat/completions"

    A test that cannot know the order of the requests, because another
    process sends them, sets ``responder``. It picks the reply from the
    request and comes before the queue.

    The server answers GET, POST, PUT, PATCH, DELETE and OPTIONS requests.
    A request with another method, such as HEAD, gets status 501 and does
    not reach the replies.

    If a responder or a reply raises, the request gets no answer and the
    client reports a broken connection. The traceback goes to standard
    error, and ``faults`` holds the exception.
    """

    def __init__(self) -> None:
        self.requests: list[StubRequest] = []
        self.default: Reply = JsonReply(chat_completion())
        self.responder: Callable[[StubRequest], Reply | None] | None = None
        self._replies: deque[Reply] = deque()
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._server = _QuietServer(("127.0.0.1", 0), self._handler())
        # The poll interval bounds how long stop() waits, once per test.
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )

    @property
    def faults(self) -> list[BaseException]:
        """The exceptions that were raised while a request was answered.

        A write that fails because the client left is not among them.
        """
        return self._server.faults

    @property
    def url(self) -> str:
        """The root URL of the server."""
        return f"http://127.0.0.1:{self._server.server_port}"

    def enqueue(self, *replies: Reply) -> None:
        """Adds replies for the next requests, in order.

        Args:
            *replies: The replies to add.
        """
        with self._lock:
            self._replies.extend(replies)

    def start(self) -> None:
        """Starts to serve requests."""
        self._thread.start()

    def stop(self) -> None:
        """Stops the server and releases every hung request."""
        self._stopping.set()
        # shutdown() waits for the serving loop, so it never returns for a
        # server that was not started.
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=5)
        self._server.server_close()

    def __enter__(self) -> StubServer:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _next_reply(self, request: StubRequest) -> Reply:
        # The lock also makes the responder see one request at a time, so it
        # can keep state without a lock of its own.
        with self._lock:
            self.requests.append(request)
            chosen = self.responder(request) if self.responder else None
            if chosen is not None:
                return chosen
            return self._replies.popleft() if self._replies else self.default

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                self._handle()

            def do_POST(self) -> None:
                self._handle()

            # Not HEAD: its answer must have no body, and a reply has one.
            do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                request = StubRequest(
                    method=self.command,
                    path=self.path,
                    headers={
                        name.lower(): value
                        for name, value in self.headers.items()
                    },
                    body=self.rfile.read(length),
                )
                try:
                    reply = stub._next_reply(request)
                except Exception as error:
                    # Also an OSError, such as a file that a responder does
                    # not find. It is not a broken connection.
                    stub._server.record(error)
                    self._break_connection()
                    return
                if isinstance(reply, JsonReply):
                    self._send_body(
                        reply.status,
                        "application/json",
                        json.dumps(reply.body).encode(),
                    )
                elif isinstance(reply, TextReply):
                    self._send_body(
                        reply.status, reply.content_type, reply.text.encode()
                    )
                elif isinstance(reply, SseReply):
                    self._send_events(reply)
                elif isinstance(reply, Hang):
                    stub._stopping.wait(_HANG_LIMIT_SECONDS)
                    self._break_connection()
                else:
                    self._break_connection()

            def _send_body(
                self, status: int, content_type: str, body: bytes
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_chunk(self, data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def _send_events(self, reply: SseReply) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                events = [*reply.events, *(["[DONE]"] if reply.done else [])]
                for sent, event in enumerate(events):
                    stopped = reply.interval and stub._stopping.wait(
                        reply.interval
                    )
                    if stopped or sent == reply.drop_after:
                        self._break_connection()
                        return
                    data = f"data: {event}\n\n".encode()
                    middle = len(data) // 2 if reply.split else len(data)
                    for part in (data[:middle], data[middle:]):
                        if part:
                            self._send_chunk(part)
                if reply.drop_after is not None:
                    self._break_connection()
                    return
                self.wfile.write(b"0\r\n\r\n")

            def _break_connection(self) -> None:
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    # The client already closed its end, which a hung
                    # request sees when the client timed out first.
                    pass

        return Handler
