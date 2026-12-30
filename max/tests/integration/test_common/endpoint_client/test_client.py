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
"""Tests of the endpoint client against a scripted local server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator

import httpx
import pytest
from test_common.endpoint_client.client import CHAT_PATH, EndpointClient
from test_common.endpoint_client.responses import (
    ConnectionFailed,
    EndpointError,
    EndpointRefused,
    ErrorBody,
    RequestTimeout,
    ServerError,
    StreamError,
)
from test_common.endpoint_client.stub_server import (
    Drop,
    Hang,
    JsonReply,
    SseReply,
    StubServer,
    TextReply,
    chat_chunk,
    chat_completion,
)

pytestmark = pytest.mark.asyncio

MODEL = "stub-model"
MESSAGES = [{"role": "user", "content": "hello"}]
WEATHER_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


@pytest.fixture
def server() -> Iterator[StubServer]:
    with StubServer() as stub:
        yield stub


class FailingTransport(httpx.AsyncBaseTransport):
    """Fails every request before it reaches the network."""

    def __init__(self, error: type[httpx.RequestError]) -> None:
        self._error = error

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        raise self._error("scripted failure", request=request)


def client_for(
    server: StubServer,
    *,
    timeout: float = 5.0,
    idle_timeout: float = 5.0,
    api_key: str | None = None,
) -> EndpointClient:
    return EndpointClient(
        server.url,
        MODEL,
        api_key=api_key,
        timeout=timeout,
        idle_timeout=idle_timeout,
    )


async def test_chat_sends_the_default_model_and_extra_fields(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        await client.chat(MESSAGES, max_tokens=7, tool_choice="required")

    request = server.requests[0]
    assert (request.method, request.path) == ("POST", CHAT_PATH)
    assert request.json() == {
        "model": MODEL,
        "messages": MESSAGES,
        "max_tokens": 7,
        "tool_choice": "required",
    }
    assert "authorization" not in request.headers


async def test_chat_sends_a_model_given_for_one_request(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        await client.chat(MESSAGES, model="other-model")

    assert server.requests[0].json() == {
        "model": "other-model",
        "messages": MESSAGES,
    }


async def test_chat_sends_an_empty_model_name(server: StubServer) -> None:
    server.enqueue(JsonReply(chat_completion()), SseReply([chat_chunk({})]))
    async with client_for(server) as client:
        await client.chat(MESSAGES, model="")
        await client.chat_stream(MESSAGES, model="")

    assert server.requests[0].json() == {"model": "", "messages": MESSAGES}
    assert server.requests[1].json() == {
        "model": "",
        "messages": MESSAGES,
        "stream": True,
    }


async def test_chat_and_chat_stream_reject_a_stream_field(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        with pytest.raises(ValueError, match="chat_stream"):
            await client.chat(MESSAGES, stream=True)
        with pytest.raises(ValueError, match="always streams"):
            await client.chat_stream(MESSAGES, stream=False)

    assert server.requests == []


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
async def test_base_url_may_end_in_v1_or_a_slash(
    server: StubServer, suffix: str
) -> None:
    async with EndpointClient(server.url + suffix, MODEL) as client:
        await client.chat(MESSAGES)

    assert server.requests[0].path == CHAT_PATH


async def test_api_key_is_sent_and_not_recorded(server: StubServer) -> None:
    async with client_for(server, api_key="secret-key") as client:
        await client.chat(MESSAGES)

        assert server.requests[0].headers["authorization"] == (
            "Bearer secret-key"
        )
        assert "secret-key" not in repr(client.exchanges)


async def test_chat_response_reads_the_first_choice(
    server: StubServer,
) -> None:
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    server.enqueue(JsonReply(chat_completion("hi there", usage=usage)))
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert response.ok
    assert response.status == 200
    assert response.content == "hi there"
    assert response.finish_reason == "stop"
    assert response.tool_calls == []
    assert response.usage is not None
    assert response.usage.prompt_tokens == 5
    assert response.usage.completion_tokens == 2
    assert response.usage.total_tokens == 7
    assert response.elapsed_ms > 0


async def test_chat_response_reads_tool_calls(server: StubServer) -> None:
    server.enqueue(
        JsonReply(
            chat_completion(
                None, tool_calls=[WEATHER_CALL], finish_reason="tool_calls"
            )
        )
    )
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert response.content is None
    assert response.finish_reason == "tool_calls"
    [call] = response.tool_calls
    assert call.id == "call_1"
    assert call.name == "get_weather"
    assert call.arguments == '{"city": "Paris"}'


async def test_a_rejection_is_a_response_and_not_an_error(
    server: StubServer,
) -> None:
    server.enqueue(
        JsonReply({"error": {"message": "prompt is too long"}}, status=400)
    )
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert not response.ok
    assert response.status == 400
    assert response.error_message == "prompt is too long"
    assert response.content is None


@pytest.mark.parametrize(
    "body",
    [{"error": "bad request"}, {"detail": "bad request"}],
)
async def test_error_message_reads_the_other_error_forms(
    server: StubServer, body: dict[str, str]
) -> None:
    server.enqueue(JsonReply(body, status=422))
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert response.error_message == "bad request"


async def test_a_body_of_the_wrong_shape_reads_as_empty(
    server: StubServer,
) -> None:
    server.enqueue(
        TextReply("<html>not json</html>"),
        JsonReply({"choices": "nope", "usage": 3}),
        JsonReply({"choices": [{"message": {"tool_calls": ["x", 1]}}]}),
    )
    async with client_for(server) as client:
        not_json = await client.chat(MESSAGES)
        wrong_types = await client.chat(MESSAGES)
        bad_tool_calls = await client.chat(MESSAGES)

    assert not_json.body is None
    assert not_json.content is None
    assert not_json.error_message is None
    with pytest.raises(ValueError):
        not_json.json()
    assert wrong_types.choices == []
    assert wrong_types.usage is None
    assert wrong_types.finish_reason is None
    assert bad_tool_calls.tool_calls == []


async def test_a_5xx_status_raises_with_the_response(
    server: StubServer,
) -> None:
    server.enqueue(JsonReply({"error": {"message": "boom"}}, status=503))
    async with client_for(server) as client:
        with pytest.raises(ServerError) as raised:
            await client.chat(MESSAGES)

    assert raised.value.response.status == 503
    assert raised.value.response.error_message == "boom"
    assert raised.value.exchange.status == 503


async def test_a_200_body_that_is_an_error_raises(server: StubServer) -> None:
    error = {"error": {"code": "502", "message": "the engine failed"}}
    server.enqueue(JsonReply(error), JsonReply(error))
    async with client_for(server) as client:
        with pytest.raises(ErrorBody, match="the engine failed") as raised:
            await client.chat(MESSAGES)
        check = await client.health_check()

        [exchange] = client.exchanges

    assert raised.value.response.status == 200
    assert exchange.error == str(raised.value)
    assert not check.healthy
    assert "the engine failed" in check.detail


@pytest.mark.parametrize("status", [401, 403, 408, 429])
async def test_a_status_that_the_request_did_not_cause_raises(
    server: StubServer, status: int
) -> None:
    server.enqueue(
        JsonReply({"error": {"message": "refused"}}, status=status),
        JsonReply({"error": {"message": "refused"}}, status=status),
    )
    async with client_for(server) as client:
        with pytest.raises(EndpointRefused) as raised:
            await client.chat(MESSAGES)
        with pytest.raises(EndpointRefused):
            await client.chat_stream(MESSAGES)

        assert [exchange.status for exchange in client.exchanges] == [
            status,
            status,
        ]

    assert raised.value.response.status == status
    assert raised.value.response.error_message == "refused"
    assert str(status) in str(raised.value)


async def test_a_server_that_hangs_raises_a_timeout(
    server: StubServer,
) -> None:
    server.enqueue(Hang())
    async with client_for(server, timeout=0.3) as client:
        with pytest.raises(RequestTimeout) as raised:
            await client.chat(MESSAGES)

    assert raised.value.exchange.status is None
    assert "timed out" in str(raised.value)


async def test_a_timeout_given_for_one_request_wins(
    server: StubServer,
) -> None:
    server.enqueue(Hang())
    async with client_for(server, timeout=30.0) as client:
        with pytest.raises(RequestTimeout) as raised:
            await client.chat(MESSAGES, timeout=0.3)

    # The limit of the client would end the request after 30 seconds.
    assert raised.value.exchange.elapsed_ms < 3000


async def test_a_dropped_connection_raises(server: StubServer) -> None:
    server.enqueue(Drop())
    async with client_for(server) as client:
        with pytest.raises(ConnectionFailed):
            await client.chat(MESSAGES)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError, ConnectionFailed),
        (httpx.ConnectTimeout, RequestTimeout),
    ],
)
async def test_a_connection_that_cannot_open_raises(
    failure: type[httpx.RequestError], expected: type[EndpointError]
) -> None:
    # No real port is reliably closed: a port that was just released can be
    # taken again, and macOS does not refuse a port that is bound and idle.
    transport = FailingTransport(failure)
    async with EndpointClient(
        "http://endpoint.invalid", MODEL, transport=transport
    ) as client:
        with pytest.raises(expected):
            await client.chat(MESSAGES)
        with pytest.raises(expected):
            await client.chat_stream(MESSAGES)

        assert [exchange.status for exchange in client.exchanges] == [
            None,
            None,
        ]


async def test_a_cancelled_request_is_recorded(server: StubServer) -> None:
    server.enqueue(Hang(), Hang())
    async with client_for(server) as client:
        tasks: list[asyncio.Task[object]] = [
            asyncio.create_task(client.chat(MESSAGES)),
            asyncio.create_task(client.chat_stream(MESSAGES)),
        ]
        await asyncio.sleep(0.2)
        for task in tasks:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        plain, streamed = client.exchanges

    assert plain.error is not None and "was cancelled" in plain.error
    assert streamed.error is not None and "was cancelled" in streamed.error
    assert (plain.stream, streamed.stream) == (False, True)


async def test_the_proxy_of_the_environment_is_used_only_on_request(
    server: StubServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    with StubServer() as proxy:
        for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(name, raising=False)
        for name in ("HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(name, proxy.url)

        async with EndpointClient(server.url, MODEL) as direct:
            await direct.chat(MESSAGES)
        async with EndpointClient(server.url, MODEL, trust_env=True) as sent:
            await sent.chat(MESSAGES)

        assert [request.path for request in server.requests] == [CHAT_PATH]
        assert [request.path for request in proxy.requests] == [
            server.url + CHAT_PATH
        ]


async def test_request_sends_any_method_and_path(server: StubServer) -> None:
    server.enqueue(JsonReply({"data": [{"id": MODEL}]}))
    async with client_for(server) as client:
        response = await client.request(
            "GET", "/v1/models", headers={"X-Trace": "abc"}
        )

    request = server.requests[0]
    assert (request.method, request.path) == ("GET", "/v1/models")
    assert request.headers["x-trace"] == "abc"
    assert response.json() == {"data": [{"id": MODEL}]}


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE", "OPTIONS"])
async def test_request_sends_a_method_other_than_get_and_post(
    server: StubServer, method: str
) -> None:
    server.enqueue(JsonReply({"done": True}))
    async with client_for(server) as client:
        response = await client.request(method, "/v1/things/1")

    assert [(sent.method, sent.path) for sent in server.requests] == [
        (method, "/v1/things/1")
    ]
    assert response.json() == {"done": True}


async def test_request_sends_a_body_as_given(server: StubServer) -> None:
    server.enqueue(JsonReply({"error": "no model"}, status=400))
    async with client_for(server) as client:
        response = await client.request(
            "POST", CHAT_PATH, json={"messages": "not a list"}
        )

    assert server.requests[0].json() == {"messages": "not a list"}
    assert response.status == 400


async def test_request_sends_a_raw_body_that_is_not_json(
    server: StubServer,
) -> None:
    server.enqueue(JsonReply({"error": "malformed"}, status=400))
    async with client_for(server) as client:
        response = await client.request(
            "POST",
            CHAT_PATH,
            content='{"messages": [',
            headers={"Content-Type": "application/json"},
        )

        assert client.exchanges[0].request == '{"messages": ['

    assert server.requests[0].body == b'{"messages": ['
    assert server.requests[0].headers["content-type"] == "application/json"
    assert response.status == 400


async def test_request_takes_json_or_content_and_not_both(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        with pytest.raises(ValueError, match="not both"):
            await client.request("POST", CHAT_PATH, json={}, content="{}")

    assert server.requests == []


async def test_a_value_that_json_does_not_allow_is_sent_as_given(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        await client.chat(MESSAGES, temperature=float("nan"))

    assert b'"temperature": NaN' in server.requests[0].body
    assert server.requests[0].headers["content-type"] == "application/json"


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
async def test_chat_reads_the_reasoning_under_either_name(
    server: StubServer, key: str
) -> None:
    message = {"role": "assistant", "content": "4", key: "2 and 2"}
    server.enqueue(
        JsonReply({"choices": [{"message": message, "finish_reason": "stop"}]})
    )
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert response.reasoning_content == "2 and 2"
    assert response.content == "4"


async def test_chat_without_reasoning_has_none(server: StubServer) -> None:
    server.enqueue(JsonReply(chat_completion("4")))
    async with client_for(server) as client:
        response = await client.chat(MESSAGES)

    assert response.reasoning_content is None


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
async def test_stream_joins_the_reasoning_deltas_under_either_name(
    server: StubServer, key: str
) -> None:
    server.enqueue(
        SseReply(
            [
                chat_chunk({key: "2 and"}),
                chat_chunk({key: " 2"}),
                chat_chunk({"content": "4"}, finish_reason="stop"),
            ]
        )
    )
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.reasoning_content == "2 and 2"
    assert response.content == "4"


async def test_stream_joins_the_content_deltas(server: StubServer) -> None:
    usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    server.enqueue(
        SseReply(
            [
                chat_chunk({"role": "assistant", "content": ""}),
                chat_chunk({"content": "Hel"}),
                chat_chunk({"content": "lo"}),
                chat_chunk({}, finish_reason="stop"),
                chat_chunk(usage=usage),
            ]
        )
    )
    async with client_for(server) as client:
        response = await client.chat_stream(
            MESSAGES, stream_options={"include_usage": True}
        )

    assert server.requests[0].json() == {
        "model": MODEL,
        "messages": MESSAGES,
        "stream_options": {"include_usage": True},
        "stream": True,
    }
    assert response.status == 200
    assert response.done
    assert len(response.events) == 5
    assert len(response.chunks) == 5
    assert response.content == "Hello"
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.total_tokens == 6
    assert response.first_event_ms is not None
    assert response.first_event_ms <= response.elapsed_ms


async def test_stream_joins_tool_call_fragments(server: StubServer) -> None:
    def fragment(index: int, **function: str) -> dict[str, object]:
        return {"index": index, "function": function}

    server.enqueue(
        SseReply(
            [
                chat_chunk(
                    {
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                **fragment(0, name="first"),
                            },
                            {"id": "call_b", **fragment(1, name="second")},
                        ]
                    }
                ),
                chat_chunk({"tool_calls": [fragment(0, arguments='{"a"')]}),
                chat_chunk({"tool_calls": [fragment(1, arguments="{}")]}),
                chat_chunk({"tool_calls": [fragment(0, arguments=": 1}")]}),
                chat_chunk({}, finish_reason="tool_calls"),
            ]
        )
    )
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    first, second = response.tool_calls
    assert (first.id, first.name, first.arguments) == (
        "call_a",
        "first",
        '{"a": 1}',
    )
    assert (second.id, second.name, second.arguments) == (
        "call_b",
        "second",
        "{}",
    )
    assert first.raw == {
        "id": "call_a",
        "type": "function",
        "index": 0,
        "function": {"name": "first", "arguments": '{"a": 1}'},
    }
    assert response.content is None
    assert response.finish_reason == "tool_calls"


async def test_stream_reads_an_event_split_across_writes(
    server: StubServer,
) -> None:
    server.enqueue(
        SseReply(
            [chat_chunk({"content": "one"}), chat_chunk({"content": "two"})],
            split=True,
        )
    )
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.content == "onetwo"
    assert response.done


async def test_stream_keeps_an_event_that_is_not_json(
    server: StubServer,
) -> None:
    server.enqueue(SseReply(["not json", chat_chunk({"content": "ok"})]))
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.events[0] == "not json"
    assert len(response.chunks) == 1
    assert response.content == "ok"


async def test_stream_that_ends_without_done_raises_with_what_arrived(
    server: StubServer,
) -> None:
    server.enqueue(SseReply([chat_chunk({"content": "cut"})], done=False))
    async with client_for(server) as client:
        with pytest.raises(StreamError, match="without the") as raised:
            await client.chat_stream(MESSAGES)

        [exchange] = client.exchanges

    response = raised.value.response
    assert response.status == 200
    assert not response.done
    assert response.content == "cut"
    assert response.error_event is None
    assert exchange.error == str(raised.value)
    assert "cut" in exchange.response_text


@pytest.mark.parametrize("done", [False, True])
async def test_stream_with_an_error_event_raises_with_what_arrived(
    server: StubServer, done: bool
) -> None:
    error = {"error": {"code": "500", "message": "the engine failed"}}
    server.enqueue(
        SseReply(
            [chat_chunk({"content": "partial"}), json.dumps(error)], done=done
        )
    )
    async with client_for(server) as client:
        with pytest.raises(StreamError, match="the engine failed") as raised:
            await client.chat_stream(MESSAGES)

        [exchange] = client.exchanges

    response = raised.value.response
    assert response.status == 200
    assert response.done == done
    assert response.content == "partial"
    assert response.tool_calls == []
    assert response.error_event == error
    assert response.error_message == "the engine failed"
    assert exchange.error == str(raised.value)


async def test_stream_keeps_no_event_after_the_done_marker(
    server: StubServer,
) -> None:
    server.enqueue(
        SseReply(
            [
                chat_chunk({"content": "kept"}),
                "[DONE]",
                chat_chunk({"content": "late"}),
            ],
            done=False,
        )
    )
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.done
    assert response.content == "kept"
    assert "late" in response.text


async def test_stream_broken_after_the_done_marker_is_a_response(
    server: StubServer,
) -> None:
    server.enqueue(SseReply([chat_chunk({"content": "whole"})], drop_after=2))
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.done
    assert response.content == "whole"
    assert client.exchanges[0].error is None


async def test_stream_rejection_has_the_error_body_and_no_events(
    server: StubServer,
) -> None:
    server.enqueue(
        JsonReply({"error": {"message": "tools not supported"}}, status=400)
    )
    async with client_for(server) as client:
        response = await client.chat_stream(MESSAGES)

    assert response.status == 400
    assert response.events == ()
    assert response.error_message == "tools not supported"
    assert response.content is None


async def test_stream_5xx_raises(server: StubServer) -> None:
    server.enqueue(JsonReply({"error": {"message": "boom"}}, status=500))
    async with client_for(server) as client:
        with pytest.raises(ServerError) as raised:
            await client.chat_stream(MESSAGES)

    assert raised.value.response.error_message == "boom"
    assert raised.value.exchange.stream


async def test_stream_broken_midway_raises_and_keeps_what_arrived(
    server: StubServer,
) -> None:
    server.enqueue(
        SseReply(
            [chat_chunk({"content": "kept"}), chat_chunk({"content": "lost"})],
            drop_after=1,
        )
    )
    async with client_for(server) as client:
        with pytest.raises(ConnectionFailed) as raised:
            await client.chat_stream(MESSAGES)

    exchange = raised.value.exchange
    assert exchange.status == 200
    assert "kept" in exchange.response_text
    assert "lost" not in exchange.response_text


async def test_stream_that_stalls_raises_a_timeout(
    server: StubServer,
) -> None:
    server.enqueue(Hang(), Hang())
    async with client_for(server, idle_timeout=0.3) as client:
        with pytest.raises(RequestTimeout) as raised:
            await client.chat_stream(MESSAGES)
    # Both limits of this client are far above the limit of the request,
    # so only that limit can end the stream in time.
    async with client_for(server, timeout=30.0, idle_timeout=30.0) as client:
        with pytest.raises(RequestTimeout) as overridden:
            await client.chat_stream(MESSAGES, idle_timeout=0.3)

    assert raised.value.exchange.stream
    assert raised.value.exchange.elapsed_ms < 3000
    assert overridden.value.exchange.elapsed_ms < 3000


async def test_stream_that_keeps_sending_stops_at_the_time_limit(
    server: StubServer,
) -> None:
    slow = [chat_chunk({"content": "tick"})] * 200
    server.enqueue(SseReply(slow, interval=0.05))
    async with client_for(server, timeout=0.5) as client:
        with pytest.raises(RequestTimeout, match="timed out") as raised:
            await client.chat_stream(MESSAGES)

        [exchange] = client.exchanges

    assert exchange is raised.value.exchange
    assert exchange.status == 200
    assert "tick" in exchange.response_text
    assert exchange.elapsed_ms < 3000


async def test_every_request_is_recorded_in_order(server: StubServer) -> None:
    server.enqueue(
        JsonReply(chat_completion("first")),
        JsonReply({"error": "bad"}, status=400),
        Drop(),
    )
    async with client_for(server) as client:
        await client.chat(MESSAGES, max_tokens=3)
        await client.chat_stream(MESSAGES)
        with pytest.raises(ConnectionFailed):
            await client.request("GET", "/v1/models")

        first, second, third = client.exchanges

    assert first.request == {
        "model": MODEL,
        "messages": MESSAGES,
        "max_tokens": 3,
    }
    assert (first.status, first.stream, first.error) == (200, False, None)
    assert "first" in first.response_text
    assert (second.status, second.stream, second.error) == (400, True, None)
    assert (third.method, third.path, third.status) == (
        "GET",
        "/v1/models",
        None,
    )
    assert third.error is not None
    assert "GET /v1/models failed" in third.error


async def test_a_record_does_not_change_with_the_callers_messages(
    server: StubServer,
) -> None:
    messages = [{"role": "user", "content": "first"}]
    server.enqueue(JsonReply(chat_completion()), SseReply([chat_chunk({})]))
    async with client_for(server) as client:
        await client.chat(messages)
        messages.append({"role": "assistant", "content": "ok"})
        messages[0]["content"] = "changed"
        await client.chat_stream(messages)

        first, second = client.exchanges

    assert first.request == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "first"}],
    }
    assert first.request == server.requests[0].json()
    assert second.request == server.requests[1].json()


async def test_health_check_passes_on_a_completion(
    server: StubServer,
) -> None:
    async with client_for(server) as client:
        check = await client.health_check()

        assert client.exchanges == []

    assert check.healthy
    assert check.status == 200
    assert check.detail == ""
    assert check.exchange.status == 200
    assert check.exchange.request == server.requests[0].json()
    assert server.requests[0].json() == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }


async def test_health_check_reports_each_failure_without_raising(
    server: StubServer,
) -> None:
    server.enqueue(
        JsonReply({"error": {"message": "crashed"}}, status=500),
        JsonReply({"error": {"message": "no such model"}}, status=404),
        JsonReply({"choices": []}),
        Drop(),
        Hang(),
        JsonReply({"error": {"message": "slow down"}}, status=429),
    )
    async with client_for(server) as client:
        crashed = await client.health_check()
        rejected = await client.health_check()
        empty = await client.health_check()
        dropped = await client.health_check()
        hung = await client.health_check(timeout=0.3)
        limited = await client.health_check()

        assert client.exchanges == []

    assert (limited.healthy, limited.status) == (False, 429)
    assert hung.exchange.error == hung.detail
    assert (crashed.healthy, crashed.status) == (False, 500)
    assert (rejected.healthy, rejected.status) == (False, 404)
    assert rejected.detail == "no such model"
    assert (empty.healthy, empty.status) == (False, 200)
    assert empty.detail == "the response has no choices"
    assert (dropped.healthy, dropped.status) == (False, None)
    assert (hung.healthy, hung.status) == (False, None)
    assert "timed out" in hung.detail


@pytest.mark.parametrize("status", [204, 302, 404])
async def test_health_check_fails_on_a_status_with_an_empty_body(
    server: StubServer, status: int
) -> None:
    server.enqueue(TextReply("", status=status))
    async with client_for(server) as client:
        check = await client.health_check()

    assert (check.healthy, check.status) == (False, status)
    assert check.detail == f"the response has status {status}"
