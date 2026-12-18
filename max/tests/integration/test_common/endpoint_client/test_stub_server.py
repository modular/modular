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
"""Tests of the scripted server itself, without the endpoint client."""

from __future__ import annotations

import time
from collections.abc import Iterator

import httpx
import pytest
from test_common.endpoint_client.stub_server import (
    Drop,
    JsonReply,
    SseReply,
    StubRequest,
    StubServer,
    TextReply,
)


@pytest.fixture
def server() -> Iterator[StubServer]:
    with StubServer() as stub:
        yield stub


def test_stub_server_stops_when_it_was_not_started() -> None:
    StubServer().stop()


def test_responder_picks_the_reply_from_the_request(server: StubServer) -> None:
    server.responder = lambda request: (
        JsonReply({"path": request.path}, status=418)
        if request.path == "/special"
        else None
    )
    server.enqueue(TextReply("queued"))

    special = httpx.get(f"{server.url}/special")
    queued = httpx.get(f"{server.url}/other")

    assert (special.status_code, special.json()) == (418, {"path": "/special"})
    assert queued.text == "queued"


def test_method_that_is_not_served_does_not_reach_the_replies(
    server: StubServer,
) -> None:
    response = httpx.head(f"{server.url}/v1/models")

    assert response.status_code == 501
    assert server.requests == []


def test_reply_that_breaks_the_connection_gives_the_caller_an_error(
    server: StubServer,
) -> None:
    server.enqueue(Drop(), SseReply(["kept", "lost"], drop_after=1))

    for _ in range(2):
        with pytest.raises(httpx.HTTPError):
            httpx.get(f"{server.url}/")

    assert len(server.requests) == 2


def test_client_that_leaves_a_stream_is_not_a_fault(
    server: StubServer,
) -> None:
    events, interval = 8, 0.05
    server.enqueue(SseReply(["event"] * events, interval=interval))

    with httpx.stream("GET", f"{server.url}/") as response:
        next(response.iter_raw())

    # The handler writes the other events to a connection that is gone,
    # which raises an OSError in it. Wait until it has sent them all.
    time.sleep(events * interval + 0.3)
    assert server.faults == []


@pytest.mark.parametrize("error", [KeyError, FileNotFoundError])
def test_responder_that_raises_is_kept_and_printed(
    error: type[Exception],
    server: StubServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A FileNotFoundError is an OSError, as a broken connection is.
    def responder(request: StubRequest) -> None:
        raise error("what the responder reads")

    server.responder = responder

    with pytest.raises(httpx.HTTPError):
        httpx.get(f"{server.url}/")

    assert [type(fault) for fault in server.faults] == [error]
    assert "what the responder reads" in capsys.readouterr().err
