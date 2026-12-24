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
"""What the stub endpoint answers to the specimen suites.

The specimen suites run in another process, so the framework's tests cannot
queue the replies in order. A specimen test names the answer it wants in
its message instead, and ``EndpointScript`` picks the reply from that.
"""

from __future__ import annotations

from test_common.endpoint_client.stub_server import (
    JsonReply,
    Reply,
    SseReply,
    StubRequest,
    chat_chunk,
    chat_completion,
)

SERVER_ERROR = "answer with status 500"
RATE_LIMITED = "answer with status 429"
REJECTION = "answer with status 400"
TOOL_CALL = "answer with a tool call"
STREAM = "answer with a stream"
SLOW_STREAM = "answer with a slow stream"
# The request itself is answered, and the endpoint is down afterwards.
OUTAGE = "go down after this answer"
# The endpoint is down from this request on.
OUTAGE_NOW = "go down now"

_ANSWERS: dict[str, Reply] = {
    SERVER_ERROR: JsonReply({"error": {"message": "it broke"}}, status=500),
    RATE_LIMITED: JsonReply({"error": {"message": "slow down"}}, status=429),
    REJECTION: JsonReply({"error": {"message": "too long"}}, status=400),
    TOOL_CALL: JsonReply(
        chat_completion(
            None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
            finish_reason="tool_calls",
        )
    ),
    STREAM: SseReply(
        [
            chat_chunk({"content": "a"}),
            chat_chunk({"content": "b"}, finish_reason="stop"),
        ]
    ),
    SLOW_STREAM: SseReply([chat_chunk({"content": "a"})] * 5, interval=0.2),
}
_DOWN = JsonReply({"error": {"message": "the endpoint is down"}}, status=503)


def user(text: str) -> list[dict[str, object]]:
    """Builds the messages of a chat request with one user message.

    Args:
        text: The content of the message.

    Returns:
        The messages.
    """
    return [{"role": "user", "content": text}]


def message_text(request: StubRequest) -> str:
    """Reads the content of the last message of a chat request.

    Args:
        request: A request that the stub server received.

    Returns:
        The content.
    """
    body = request.json()
    assert isinstance(body, dict)
    return str(body["messages"][-1]["content"])


class EndpointScript:
    """Picks the reply of the stub endpoint from the request.

    Set an instance as the ``responder`` of a ``StubServer``.

    Args:
        down: Whether the endpoint is down from the start.
        failures: How many requests an outage fails before the endpoint
            works again. ``None`` is an outage without an end.
        down_reply: What the endpoint answers while it is down.
    """

    def __init__(
        self,
        *,
        down: bool = False,
        failures: int | None = None,
        down_reply: Reply = _DOWN,
    ) -> None:
        self._down = down
        self._failures = failures
        self._left = failures
        self._down_reply = down_reply

    def __call__(self, request: StubRequest) -> Reply | None:
        text = message_text(request)
        if text in (OUTAGE, OUTAGE_NOW):
            self._down = True
            self._left = self._failures
            if text == OUTAGE:
                return None
        if self._down:
            if self._left != 0:
                if self._left is not None:
                    self._left -= 1
                return self._down_reply
            self._down = False
        return _ANSWERS.get(text)
