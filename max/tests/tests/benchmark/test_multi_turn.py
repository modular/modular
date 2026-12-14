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
"""Tests for benchmark_shared.multi_turn."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable
from typing import Any, Generic, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

import msgspec
import pytest
from max.benchmark.benchmark_shared.config import (
    SamplingConfig,
    ServingBenchmarkConfig,
)
from max.benchmark.benchmark_shared.datasets.response_format_augmentation import (
    move_first_turn_response_format,
)
from max.benchmark.benchmark_shared.datasets.types import (
    AssistantToolCall,
    ChatMessage,
    ChatSamples,
    ChatSession,
    ImageContentBlock,
    IndexedChatSession,
    OpenAIImage,
    ReasoningField,
    RequestSamples,
    ResponseFormat,
    SampledRequest,
    SessionMessage,
    SharedContext,
    TextContentBlock,
    ToolCallFunction,
)
from max.benchmark.benchmark_shared.multi_turn import (
    ConcurrentTurnsRequestDriver,
    chat_judge_session_driver,
    chat_session_driver,
    prerun_warmup_turns,
    run_chat_judge_benchmark,
)
from max.benchmark.benchmark_shared.request import (
    BaseRequestFuncInput,
    ChatWireHistory,
    OpenAIChatCompletionsRequestDriver,
    RequestCounter,
    RequestDriver,
    RequestFuncInput,
    RequestFuncOutput,
    ServerTokenStats,
)
from max.benchmark.benchmark_shared.seeds import Seeds
from max.benchmark.benchmark_shared.single_turn import prime_shared_contexts
from pytest_mock import MockerFixture
from tests.benchmark.benchmark_fakes import (
    CapturingDriver,
    FakeDriver,
    StreamBody,
    make_request_input,
    make_session,
    mock_chat_stream,
    sent_bodies,
    sent_json,
)

_Snapshot = TypeVar("_Snapshot")


class _SnapshottingDriver(FakeDriver, Generic[_Snapshot]):
    """Driver that records ``snapshot(request)`` for each request it sends.

    The session reuses one ``RequestFuncInput``, so ``snapshot`` must copy any
    field that later turns mutate; a stored reference would alias that
    instance.
    """

    def __init__(
        self, snapshot: Callable[[RequestFuncInput], _Snapshot]
    ) -> None:
        super().__init__()
        self._snapshot = snapshot
        self.sent: list[_Snapshot] = []

    async def request(
        self, request_func_input: BaseRequestFuncInput
    ) -> RequestFuncOutput:
        assert isinstance(request_func_input, RequestFuncInput)
        self.sent.append(self._snapshot(request_func_input))
        return RequestFuncOutput(
            success=True, latency=0.1, ttft=0.05, generated_text="ok"
        )


def _response_format_and_ignore_eos(
    request_func_input: RequestFuncInput,
) -> tuple[ResponseFormat | None, bool]:
    return (request_func_input.response_format, request_func_input.ignore_eos)


def _make_4turn_session(
    prefix_turns: int = 0,
    delay_ms: float = 1000.0,
) -> ChatSession:
    """Create a 4-turn chat session for testing prefix_turns behavior."""
    return ChatSession(
        id=0,
        messages=[
            SessionMessage(source="user", content="Turn 1", num_tokens=5),
            SessionMessage(
                source="assistant",
                content="",
                num_tokens=5,
                delay_until_next_message=delay_ms,
            ),
            SessionMessage(source="user", content="Turn 2", num_tokens=5),
            SessionMessage(
                source="assistant",
                content="",
                num_tokens=5,
                delay_until_next_message=delay_ms,
            ),
            SessionMessage(source="user", content="Turn 3", num_tokens=5),
            SessionMessage(
                source="assistant",
                content="",
                num_tokens=5,
                delay_until_next_message=delay_ms,
            ),
            SessionMessage(source="user", content="Turn 4", num_tokens=5),
            SessionMessage(
                source="assistant",
                content="",
                num_tokens=5,
            ),
        ],
        prefix_turns=prefix_turns,
    )


def test_chat_session_driver_constrains_only_the_marked_turns() -> None:
    """A per-turn constraint applies to its own turn and no other.

    The marked turn sits between two unmarked ones, so a leak in either
    direction fails.
    """
    response_format: ResponseFormat = {"type": "json_object"}
    driver = _SnapshottingDriver(_response_format_and_ignore_eos)

    async def run_test() -> None:
        messages = [
            SessionMessage(source="user", content="one", num_tokens=5),
            SessionMessage(source="assistant", content="", num_tokens=5),
            SessionMessage(
                source="user",
                content="two",
                num_tokens=5,
                response_format=response_format,
            ),
            SessionMessage(source="assistant", content="", num_tokens=5),
            SessionMessage(source="user", content="three", num_tokens=5),
            SessionMessage(source="assistant", content="", num_tokens=5),
        ]
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())

    assert driver.sent == [
        (None, True),
        (response_format, False),
        (None, True),
    ]


def test_moved_first_turn_constraint_is_sent_on_the_first_sent_turn() -> None:
    """A replayed prefix never sends `response_format`, so a moved constraint
    must sit on the first turn past the prefix, and only there."""
    response_format: ResponseFormat = {"type": "json_object"}
    driver = _SnapshottingDriver(_response_format_and_ignore_eos)

    session = make_session(0, num_user_turns=4)
    session.messages[0].response_format = response_format
    moved = move_first_turn_response_format(
        dataclasses.replace(session, prefix_turns=2)
    )

    asyncio.run(
        chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, moved),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )
    )

    assert driver.sent == [(response_format, False), (None, True)]


def _replayed_history(
    reply: RequestFuncOutput,
    strip_harmony_wire_tags: bool = False,
    second_turn_images: list[OpenAIImage] | None = None,
) -> list[dict[str, object]]:
    """The second turn's messages after a first turn returns ``reply``."""
    payloads: list[list[dict[str, object]]] = []

    class ReplyDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            assert isinstance(request_func_input, RequestFuncInput)
            assert isinstance(request_func_input.prompt, list)
            payloads.append(
                [
                    m.model_dump(exclude_none=True)
                    for m in request_func_input.prompt
                ]
            )
            return dataclasses.replace(reply)

    messages = [
        SessionMessage(source="user", content="one", num_tokens=5),
        SessionMessage(source="assistant", content="", num_tokens=5),
        SessionMessage(
            source="user",
            content="two",
            num_tokens=5,
            images=second_turn_images or [],
        ),
        SessionMessage(source="assistant", content="", num_tokens=5),
    ]
    asyncio.run(
        chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=ReplyDriver(),
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            strip_harmony_wire_tags=strip_harmony_wire_tags,
        )
    )
    assert len(payloads) == 2
    return payloads[1][1:]


def _reply(
    generated_text: str,
    *,
    content_text: str = "",
    reasoning_text: str = "",
    reasoning_field: ReasoningField = "reasoning_content",
    tool_calls: list[AssistantToolCall] | None = None,
) -> RequestFuncOutput:
    return RequestFuncOutput(
        success=True,
        latency=0.1,
        ttft=0.05,
        generated_text=generated_text,
        content_text=content_text,
        reasoning_text=reasoning_text,
        reasoning_field=reasoning_field,
        tool_calls=tool_calls or [],
    )


_USER_TWO = {"role": "user", "content": [{"type": "text", "text": "two"}]}


def test_replays_a_content_only_reply_as_content() -> None:
    history = _replayed_history(_reply("answer.", content_text="answer."))
    assert history == [
        {"role": "assistant", "content": "answer."},
        _USER_TWO,
    ]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_replays_reasoning_under_the_key_the_server_used(
    field: ReasoningField,
) -> None:
    """Reasoning is never merged into content; it goes back under the key it
    arrived in, so a server that reads either one gets it."""
    history = _replayed_history(
        _reply(
            generated_text="think.answer.",
            reasoning_text="think.",
            reasoning_field=field,
            content_text="answer.",
        )
    )
    assert history == [
        {"role": "assistant", "content": "answer.", field: "think."},
        _USER_TWO,
    ]


def test_replays_tool_calls_and_answers_each_by_id() -> None:
    """A reply that called tools goes back with its calls, and the next turn is
    the calls' results, answered by id: the drawn turn answers the first call
    and the second gets an empty result.

    A tool result stands in for the user turn and its content is plain text,
    not content parts.
    """
    calls = [
        AssistantToolCall(
            id=f"call_{i}",
            function=ToolCallFunction(name="run_shell", arguments=args),
        )
        for i, args in enumerate(('{"cmd":"ls"}', '{"cmd":"pwd"}'))
    ]
    history = _replayed_history(
        _reply(
            generated_text="think.",
            reasoning_text="think.",
            tool_calls=calls,
        )
    )
    assert history == [
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "think.",
            "tool_calls": [c.model_dump() for c in calls],
        },
        {"role": "tool", "content": "two", "tool_call_id": "call_0"},
        {"role": "tool", "content": "", "tool_call_id": "call_1"},
    ]


def test_sends_a_tool_turns_images_after_the_results() -> None:
    """MAX rejects image parts in a tool message, so they follow it."""
    call = AssistantToolCall(
        id="call_0",
        function=ToolCallFunction(name="run_shell", arguments="{}"),
    )
    history = _replayed_history(
        _reply(generated_text="", tool_calls=[call]),
        second_turn_images=[
            {
                "type": "image_url",
                "image_url": {"url": "https://example.test/cat.png"},
            }
        ],
    )
    image = {
        "type": "image_url",
        "image_url": {"url": "https://example.test/cat.png"},
    }
    assert history == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call.model_dump()],
        },
        {"role": "tool", "content": "two", "tool_call_id": "call_0"},
        {"role": "user", "content": [image]},
    ]


def test_a_truncated_tool_call_replays_the_text_instead() -> None:
    """Arguments cut off by the output budget are not valid JSON to replay."""
    call = AssistantToolCall(
        id="call_0",
        function=ToolCallFunction(name="run_shell", arguments='{"cmd": "l'),
    )
    history = _replayed_history(_reply("answer.", tool_calls=[call]))
    assert history == [
        {"role": "assistant", "content": [{"type": "text", "text": "answer."}]},
        _USER_TWO,
    ]


def test_replay_falls_back_to_generated_text_without_chat_fields() -> None:
    """A driver that records only the merged text still gets a history."""
    history = _replayed_history(_reply("ok"))
    assert history == [
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        _USER_TWO,
    ]


def test_replayed_turns_carry_only_the_fields_that_are_set() -> None:
    """Unset message fields stay off the wire, not sent as nulls."""
    call = AssistantToolCall(
        id="call_0",
        function=ToolCallFunction(name="run_shell", arguments="{}"),
    )
    encoded = ChatWireHistory().encode(
        [
            ChatMessage(role="assistant", content="", tool_calls=[call]),
            ChatMessage(role="tool", content="two", tool_call_id="call_0"),
            ChatMessage(role="user", content=[TextContentBlock(text="next")]),
        ]
    )

    assert msgspec.json.decode(encoded) == [
        {"role": "assistant", "content": "", "tool_calls": [call.model_dump()]},
        {"role": "tool", "content": "two", "tool_call_id": "call_0"},
        {"role": "user", "content": [{"type": "text", "text": "next"}]},
    ]


def test_parallel_tool_calls_count_their_framing_before_the_length_check() -> (
    None
):
    """A replayed turn's extra messages are charged before it is sent.

    The drawn turn's text is in the length already; what three tool results add
    is the framing of every message past the first. Charging it after the check
    would send a prompt past the limit the check exists to respect.
    """
    calls = [
        AssistantToolCall(
            id=f"call_{i}",
            function=ToolCallFunction(name="run_shell", arguments="{}"),
        )
        for i in range(3)
    ]
    prompt_lens: list[int] = []

    class ReplyDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            assert isinstance(request_func_input, RequestFuncInput)
            prompt_lens.append(request_func_input.prompt_len)
            return _reply("", tool_calls=calls)

    messages = [
        SessionMessage(source="user", content="one", num_tokens=5),
        SessionMessage(source="assistant", content="", num_tokens=5),
        SessionMessage(source="user", content="two", num_tokens=5),
        SessionMessage(source="assistant", content="", num_tokens=5),
    ]
    asyncio.run(
        chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=ReplyDriver(),
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=25,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )
    )

    # 15 tokens of drawn text -- two user messages, plus the first turn's
    # reply charged back at its drawn length -- and 16 of tool-result framing,
    # plus the drawn 5-token reply, is 36 against a 25-token limit. The check
    # before the framing was counted saw 20 and sent it.
    assert prompt_lens == [5]


def test_chat_session_driver_tags_every_turn_with_its_adapter() -> None:
    class OkDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            return RequestFuncOutput(
                success=True, latency=0.1, ttft=0.05, generated_text="ok"
            )

    messages = [
        SessionMessage(source="user", content="one", num_tokens=5),
        SessionMessage(source="assistant", content="", num_tokens=5),
        SessionMessage(source="user", content="two", num_tokens=5),
        SessionMessage(source="assistant", content="", num_tokens=5),
    ]
    outputs = asyncio.run(
        chat_session_driver(
            model_id="adapter-a",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=OkDriver(),
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            lora_id="adapter-a",
        )
    )

    assert [o.lora_id for o in outputs] == ["adapter-a", "adapter-a"]


def test_chat_session_driver_disable_ignore_eos_covers_every_turn() -> None:
    """With the flag, no turn ignores EOS."""
    driver = _SnapshottingDriver(lambda request: request.ignore_eos)

    async def run_test() -> None:
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, _make_4turn_session(delay_ms=0.0)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            disable_ignore_eos=True,
        )

    asyncio.run(run_test())

    assert driver.sent == [False, False, False, False]


@pytest.mark.parametrize(
    ("strip", "replayed", "second_prompt_len"),
    [
        (True, "thinkanswer", 22),
        (False, "<|channel|>think<|message|>answer<|end|>", 25),
    ],
    ids=["stripped", "kept_by_default"],
)
def test_chat_session_driver_strips_harmony_wire_tags_from_history(
    strip: bool, replayed: str, second_prompt_len: int
) -> None:
    """A Harmony chat template rejects wire tags in message text, so a
    response that echoes them would end the session at the next turn.

    Each tag is one token, so a stripped tag also leaves the next turn's
    ``prompt_len``.
    """
    histories: list[list[str]] = []
    prompt_lens: list[int] = []

    class EchoingDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            assert isinstance(request_func_input, RequestFuncInput)
            assert isinstance(request_func_input.prompt, list)
            prompt_lens.append(request_func_input.prompt_len)
            histories.append(
                [
                    block.text
                    for message in request_func_input.prompt
                    for block in message.content
                    if isinstance(block, TextContentBlock)
                ]
            )
            return RequestFuncOutput(
                success=True,
                latency=0.1,
                ttft=0.05,
                generated_text="<|channel|>think<|message|>answer<|end|>",
                server_token_stats=ServerTokenStats(completion_tokens=5),
            )

    async def run_test() -> None:
        messages = [
            SessionMessage(source="user", content="one", num_tokens=10),
            SessionMessage(source="assistant", content="", num_tokens=50),
            SessionMessage(source="user", content="two", num_tokens=10),
            SessionMessage(source="assistant", content="", num_tokens=50),
        ]
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=EchoingDriver(),
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            strip_harmony_wire_tags=strip,
        )

    asyncio.run(run_test())

    assert histories[1] == ["one", replayed, "two"]
    assert prompt_lens == [10, second_prompt_len]


@pytest.mark.parametrize(
    "strip", [True, False], ids=["stripped", "kept_by_default"]
)
def test_strips_harmony_wire_tags_from_a_structured_reply(strip: bool) -> None:
    """A structured reply replays content, reasoning and tool-call arguments in
    their own fields, so the strip has to reach those fields too.

    A Harmony chat template rejects wire tags in message text, and the default
    replay no longer puts the reply in ``generated_text``.
    """
    call = AssistantToolCall(
        id="call_0",
        function=ToolCallFunction(
            name="run_shell", arguments='{"note":"<|call|>"}'
        ),
    )
    assistant = _replayed_history(
        _reply(
            "<|channel|>think<|message|>answer<|end|>",
            content_text="<|message|>answer<|end|>",
            reasoning_text="<|channel|>think",
            tool_calls=[call],
        ),
        strip_harmony_wire_tags=strip,
    )[0]

    assert assistant["content"] == (
        "answer" if strip else "<|message|>answer<|end|>"
    )
    assert assistant["reasoning_content"] == (
        "think" if strip else "<|channel|>think"
    )
    tool_calls = assistant["tool_calls"]
    assert isinstance(tool_calls, list)
    # The call survives either way: the tag sits inside its JSON arguments, so
    # stripping them leaves valid JSON rather than a call to drop.
    assert tool_calls[0]["function"]["arguments"] == (
        '{"note":""}' if strip else '{"note":"<|call|>"}'
    )


@pytest.mark.parametrize(
    ("completion_tokens", "second_prompt_len"),
    [(2, 22), (None, 70)],
    ids=["server_reported", "fallback_to_the_draw"],
)
def test_chat_len_charges_what_the_turn_generated(
    completion_tokens: int | None, second_prompt_len: int
) -> None:
    """A turn's prompt carries what the previous turn produced, not what it
    drew.

    A turn that ends before its drawn length -- a constrained one stops at
    schema completion -- would otherwise report a ``prompt_len`` the next turn
    never sends, and the overcount compounds down the session. Where the server
    reports no usage the draw is the best estimate available, and it is exact
    for an ``ignore_eos`` turn.
    """
    prompt_lens: list[int] = []

    class ShortResponseDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            assert isinstance(request_func_input, RequestFuncInput)
            prompt_lens.append(request_func_input.prompt_len)
            return RequestFuncOutput(
                success=True,
                latency=0.1,
                ttft=0.05,
                generated_text="{}",
                server_token_stats=ServerTokenStats(
                    completion_tokens=completion_tokens
                ),
            )

    async def run_test() -> None:
        messages = [
            SessionMessage(source="user", content="one", num_tokens=10),
            SessionMessage(source="assistant", content="", num_tokens=50),
            SessionMessage(source="user", content="two", num_tokens=10),
            SessionMessage(source="assistant", content="", num_tokens=50),
        ]
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=ShortResponseDriver(),
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())

    assert prompt_lens == [10, second_prompt_len]


def _make_session_with_id(session_id: int, prefix_turns: int) -> ChatSession:
    """Helper: 4-turn session with a specific id."""
    session = _make_4turn_session(prefix_turns=prefix_turns)
    return dataclasses.replace(session, id=session_id)


def _run_prerun_warmup(
    sessions: list[ChatSession],
    request_driver: RequestDriver,
    max_chat_len: int = 4096,
) -> None:
    asyncio.run(
        prerun_warmup_turns(
            sessions=sessions,
            request_driver=request_driver,
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            max_chat_len=max_chat_len,
            sampling=SamplingConfig(),
            max_concurrency=128,
        )
    )


def test_chat_session_driver_forwards_sampling_params() -> None:
    """Test that chat_session_driver forwards temperature, top_p, top_k."""

    driver = CapturingDriver()

    async def run_test() -> None:
        chat_session = ChatSession(
            id=0,
            messages=[
                SessionMessage(source="user", content="Hi", num_tokens=5),
                SessionMessage(
                    source="assistant", content="Hello", num_tokens=5
                ),
            ],
        )
        request_counter = RequestCounter(max_requests=10, total_sent_requests=0)

        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=request_counter,
            indexed=IndexedChatSession(0, chat_session),
            max_chat_len=4096,
            sampling=SamplingConfig(temperature=0.7, top_p=0.9, top_k=50),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())

    assert len(driver.calls) == 1
    assert driver.calls[0].sampling.temperature == 0.7
    assert driver.calls[0].sampling.top_p == 0.9
    assert driver.calls[0].sampling.top_k == 50


def test_chat_session_driver_run_prefix_prepends_first_turn() -> None:
    """First user message gets the run prefix when run_prefix is set."""

    driver = CapturingDriver()

    async def run_test() -> None:
        chat_session = ChatSession(
            id=0,
            messages=[
                SessionMessage(source="user", content="Hi", num_tokens=5),
                SessionMessage(
                    source="assistant", content="Hello", num_tokens=5
                ),
                SessionMessage(source="user", content="Again", num_tokens=5),
                SessionMessage(source="assistant", content="Hi", num_tokens=5),
            ],
        )
        request_counter = RequestCounter(max_requests=10, total_sent_requests=0)

        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=request_counter,
            indexed=IndexedChatSession(0, chat_session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            run_prefix="RUN-UUID: ",
            run_prefix_len=4,
        )

    asyncio.run(run_test())

    assert len(driver.calls) == 2
    assert isinstance(driver.calls[0].prompt, list)
    first_user_content_block = driver.calls[0].prompt[0].content[0]
    assert isinstance(first_user_content_block, TextContentBlock)
    first_user_text = first_user_content_block.text
    assert first_user_text.endswith("Hi")
    assert first_user_text != "Hi"
    assert isinstance(driver.calls[1].prompt, list)
    second_user_content_block = driver.calls[1].prompt[2].content[0]
    assert isinstance(second_user_content_block, TextContentBlock)
    second_user_text = second_user_content_block.text
    assert second_user_text == "Again"


def test_chat_session_driver_attaches_turn_images() -> None:
    """A user turn carrying images gets an ImageContentBlock appended after
    the TextContentBlock; turns without images stay text-only."""
    image: OpenAIImage = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,AAA"},
    }

    async def run_test() -> list[RequestFuncInput]:
        chat_session = ChatSession(
            id=0,
            messages=[
                SessionMessage(
                    source="user", content="Hi", num_tokens=5, images=[image]
                ),
                SessionMessage(
                    source="assistant", content="Hello", num_tokens=5
                ),
                SessionMessage(source="user", content="Again", num_tokens=5),
                SessionMessage(source="assistant", content="Hi", num_tokens=5),
            ],
        )
        driver = CapturingDriver()
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(max_requests=10),
            indexed=IndexedChatSession(0, chat_session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )
        return driver.calls

    calls = asyncio.run(run_test())
    assert len(calls) == 2

    assert isinstance(calls[0].prompt, list)
    first_user_content = calls[0].prompt[0].content
    assert len(first_user_content) == 2
    assert isinstance(first_user_content[0], TextContentBlock)
    image_block = first_user_content[1]
    assert isinstance(image_block, ImageContentBlock)
    assert image_block.image_url.url == image["image_url"]["url"]

    assert isinstance(calls[1].prompt, list)
    second_user_content = calls[1].prompt[2].content
    assert len(second_user_content) == 1
    assert isinstance(second_user_content[0], TextContentBlock)


def test_chat_session_driver_marks_a_history_that_carries_an_image() -> None:
    """Once an image is in the history every later turn resends it, so the
    driver records that rather than rescanning the history per turn."""
    image: OpenAIImage = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,AAA"},
    }
    driver = _SnapshottingDriver(
        lambda request_func_input: request_func_input.prompt_carries_image
    )

    async def run_test() -> None:
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(max_requests=10),
            indexed=IndexedChatSession(
                0,
                ChatSession(
                    id=0,
                    messages=[
                        SessionMessage(
                            source="user", content="Hi", num_tokens=5
                        ),
                        SessionMessage(
                            source="assistant", content="Hello", num_tokens=5
                        ),
                        SessionMessage(
                            source="user",
                            content="And?",
                            num_tokens=5,
                            images=[image],
                        ),
                        SessionMessage(
                            source="assistant", content="A cat", num_tokens=5
                        ),
                        SessionMessage(
                            source="user", content="More", num_tokens=5
                        ),
                        SessionMessage(
                            source="assistant", content="Ok", num_tokens=5
                        ),
                    ],
                ),
            ),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())
    assert driver.sent == [False, True, True]


@pytest.mark.parametrize(
    ("prefix_turns", "expected_outputs"),
    [
        pytest.param(2, 2, id="excluded_from_results"),
        pytest.param(0, 4, id="zero_is_noop"),
    ],
)
def test_prefix_turns_results(prefix_turns: int, expected_outputs: int) -> None:
    """Prefix turns of a 4-turn session are left out of the results."""

    async def run_test() -> list[RequestFuncOutput]:
        session = _make_4turn_session(prefix_turns=prefix_turns)
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        return await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=counter,
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    outputs = asyncio.run(run_test())
    assert len(outputs) == expected_outputs


def test_prefix_turns_dont_count_against_max_requests() -> None:
    """Prefix turns should not consume max_requests budget."""

    async def run_test() -> tuple[list[RequestFuncOutput], int, int]:
        session = _make_4turn_session(prefix_turns=2)
        counter = RequestCounter(max_requests=2)
        driver = CapturingDriver()
        outputs = await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=counter,
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )
        return outputs, len(driver.calls), counter.total_sent_requests

    outputs, total_calls, counter_value = asyncio.run(run_test())
    # Prefix turns are built locally, so only measured turns hit the server.
    assert total_calls == 2
    assert counter_value == 2
    assert len(outputs) == 2


def test_prefix_turns_no_server_or_delays() -> None:
    """Prefix turns are built locally: no server calls. Pre-warmed sessions
    get a phase-spread jitter before turn 3, plus the turn 3→4 inter-turn delay."""
    sleep_calls: list[float] = []

    async def mock_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def run_test() -> int:
        session = _make_4turn_session(prefix_turns=2, delay_ms=5000.0)
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        with patch("asyncio.sleep", side_effect=mock_sleep):
            await chat_session_driver(
                model_id="test",
                api_url="http://localhost:8000/v1/chat/completions",
                request_driver=driver,
                request_counter=counter,
                indexed=IndexedChatSession(0, session),
                max_chat_len=4096,
                sampling=SamplingConfig(),
                seeds=Seeds(0),
            )
        return len(driver.calls)

    total_calls = asyncio.run(run_test())
    # Prefix turns don't hit the server.
    assert total_calls == 2
    # sleep[0]: phase-spread jitter in [0, 5.0] from messages[3] (last prefix asst)
    # sleep[1]: inter-turn delay after turn 3 (5.0 s)
    assert len(sleep_calls) == 2
    assert 0.0 <= sleep_calls[0] <= 5.0
    assert sleep_calls[1] == pytest.approx(5.0)


def test_prerun_warmup_turns_one_request_per_session_with_prefix() -> None:
    """Each session with prefix_turns>0 produces exactly one warmup request."""
    sessions = [
        _make_session_with_id(0, prefix_turns=0),
        _make_session_with_id(1, prefix_turns=2),
        _make_session_with_id(2, prefix_turns=0),
        _make_session_with_id(3, prefix_turns=3),
    ]
    driver = CapturingDriver()

    _run_prerun_warmup(sessions, driver)
    # Sessions 1 and 3 fire one request each; sessions with
    # prefix_turns=0 fire nothing.
    assert len(driver.calls) == 2
    assert {call.session_id for call in driver.calls} == {"1", "3"}
    assert all(call.ignore_eos is True for call in driver.calls)


def test_prerun_warmup_turns_raises_on_failed_request() -> None:
    """A failed warmup request fails the benchmark instead of being silently
    ignored (matches the check `prime_shared_contexts` has for single-turn).
    """
    sessions = [_make_session_with_id(0, prefix_turns=2)]

    class _FailingDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            assert isinstance(request_func_input, RequestFuncInput)
            return RequestFuncOutput(
                success=False,
                error="simulated timeout",
                prompt_len=request_func_input.prompt_len,
            )

    with pytest.raises(ValueError, match="simulated timeout"):
        _run_prerun_warmup(sessions, _FailingDriver())


def test_prerun_warmup_turns_request_prompt_is_last_turn_prefix() -> None:
    """For prefix_turns=N, the one request's prompt = dataset messages[0:2N-1]."""
    session = _make_session_with_id(0, prefix_turns=3)
    msgs = session.messages
    driver = CapturingDriver()

    _run_prerun_warmup([session], driver)
    assert len(driver.calls) == 1
    call = driver.calls[0]
    # prefix_turns=3 means the prompt is messages[0:5]:
    # [user_1, asst_1, user_2, asst_2, user_3].
    assert len(call.prompt) == 5
    last = call.prompt[-1]
    assert not isinstance(last, str)
    block = last.content[0]
    assert isinstance(block, TextContentBlock)
    assert block.text == msgs[4].content  # user_3
    assert call.max_tokens == msgs[5].num_tokens  # dataset turn-3 output


def test_prerun_warmup_turns_attaches_prefix_images() -> None:
    """The single warmup request for a prefix session carries any images
    attached to the prefix's user turns."""
    image: OpenAIImage = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,BBB"},
    }
    session = _make_session_with_id(0, prefix_turns=1)
    session.messages[0].images.append(image)  # first user turn (in prefix)
    driver = CapturingDriver()

    _run_prerun_warmup([session], driver)
    assert len(driver.calls) == 1
    assert driver.calls[0].prompt_carries_image
    last = driver.calls[0].prompt[-1]
    assert not isinstance(last, str)
    assert len(last.content) == 2
    assert isinstance(last.content[0], TextContentBlock)
    image_block = last.content[1]
    assert isinstance(image_block, ImageContentBlock)
    assert image_block.image_url.url == image["image_url"]["url"]


def test_prerun_warmup_turns_cross_session_parallelism() -> None:
    """Requests for different sessions fire concurrently."""

    enter_count = 0
    max_concurrent_seen = 0
    in_flight = 0
    release = asyncio.Event()

    class _SlowDriver(FakeDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            nonlocal enter_count, max_concurrent_seen, in_flight
            enter_count += 1
            in_flight += 1
            max_concurrent_seen = max(max_concurrent_seen, in_flight)
            try:
                if enter_count >= 3:
                    release.set()
                await release.wait()
            finally:
                in_flight -= 1
            assert isinstance(request_func_input, RequestFuncInput)
            return RequestFuncOutput(
                success=True,
                latency=0.0,
                ttft=0.0,
                prompt_len=request_func_input.prompt_len,
                generated_text="ok",
            )

    # 3 sessions, one request each. All 3 should overlap.
    sessions = [_make_session_with_id(i, prefix_turns=2) for i in range(3)]

    _run_prerun_warmup(sessions, _SlowDriver())
    # If serialised, only one would be in flight before release fires.
    assert max_concurrent_seen == 3


def test_prerun_warmup_turns_noop_without_prefix_sessions() -> None:
    """When no session has prefix_turns > 0, no requests are issued."""
    sessions = [_make_session_with_id(idx, prefix_turns=0) for idx in range(3)]
    driver = CapturingDriver()

    _run_prerun_warmup(sessions, driver)
    assert driver.calls == []


def test_prerun_warmup_turns_respects_chat_length_budget() -> None:
    """Turns that would overflow max_chat_len are dropped."""
    # Each turn = 5 user + 5 asst tokens. With max_chat_len=15, only
    # turn 1 fits.
    session = _make_session_with_id(0, prefix_turns=3)
    driver = CapturingDriver()

    _run_prerun_warmup([session], driver, max_chat_len=15)
    assert len(driver.calls) == 1


def _make_chat_judge_session(
    session_id: int,
    num_user_turns: int = 2,
) -> ChatSession:
    """Self-contained per-turn session with a system message at turn 0
    and `num_user_turns` user turns (no assistant turns)."""
    messages: list[SessionMessage] = [
        SessionMessage(
            source="system", content="You are a judge.", num_tokens=4
        )
    ]
    for i in range(num_user_turns):
        messages.append(
            SessionMessage(source="user", content=f"Item {i}", num_tokens=5)
        )
    return ChatSession(id=session_id, messages=messages)


@pytest.mark.asyncio
async def test_run_chat_judge_benchmark_smoke_with_system_role() -> None:
    """Orchestrator runs multiple sessions with system role end-to-end:
    outputs are collected per session and every call carries the
    system+user prompt without crashing through the TaskGroup wrapper."""
    driver = CapturingDriver()
    sessions = [
        _make_chat_judge_session(0, num_user_turns=2),
        _make_chat_judge_session(1, num_user_turns=3),
    ]
    outputs_by_session = await run_chat_judge_benchmark(
        chat_sessions=sessions,
        max_output_tokens=16,
        max_requests=10,
        semaphore=asyncio.Semaphore(len(sessions)),
        benchmark_should_end_time=None,
        request_driver=driver,
        model_id="test-model",
        api_url="http://localhost:8000/v1/chat/completions",
        lora_manager=None,
        warmup_delay_ms=0.0,
        max_concurrency=None,
        sampling=SamplingConfig(),
    )

    assert set(outputs_by_session.keys()) == {"0", "1"}
    assert len(outputs_by_session["0"]) == 2
    assert len(outputs_by_session["1"]) == 3
    assert len(driver.calls) == 5
    for call in driver.calls:
        assert isinstance(call.prompt, list)
        assert len(call.prompt) == 2
        assert call.prompt[0].role == "system"
        assert call.prompt[1].role == "user"
        assert call.prompt_len == 4 + 5  # system + user tokens


def test_chat_judge_driver_sleeps_between_turns() -> None:
    """The driver sleeps each user message's delay between turns and skips
    the sleep after the final turn (which carries no delay)."""
    session = ChatSession(
        id=0,
        messages=[
            SessionMessage(source="system", content="judge", num_tokens=4),
            SessionMessage(
                source="user",
                content="i0",
                num_tokens=5,
                delay_until_next_message=250.0,
            ),
            SessionMessage(
                source="user",
                content="i1",
                num_tokens=5,
                delay_until_next_message=750.0,
            ),
            SessionMessage(source="user", content="i2", num_tokens=5),
        ],
    )
    sleep_calls: list[float] = []

    async def mock_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def run_test() -> list[RequestFuncOutput]:
        with patch("asyncio.sleep", side_effect=mock_sleep):
            return await chat_judge_session_driver(
                model_id="test",
                api_url="http://localhost:8000/v1/chat/completions",
                request_driver=CapturingDriver(),
                request_counter=RequestCounter(max_requests=100),
                chat_session=session,
                max_output_tokens=16,
                sampling=SamplingConfig(),
                benchmark_should_end_time=None,
            )

    outputs = asyncio.run(run_test())
    assert len(outputs) == 3
    # Inter-turn delays (seconds) fire between turns only, not after the last.
    assert sleep_calls == pytest.approx([0.25, 0.75])


def test_chat_judge_driver_interturn_sleep_deadline_skip() -> None:
    """An inter-turn delay that would exceed the deadline returns early."""
    session = ChatSession(
        id=0,
        messages=[
            SessionMessage(
                source="user",
                content="i0",
                num_tokens=5,
                delay_until_next_message=60_000,  # 60 s
            ),
            SessionMessage(source="user", content="i1", num_tokens=5),
        ],
    )

    async def run_test() -> list[RequestFuncOutput]:
        deadline = time.perf_counter_ns() + 1_000_000  # 1 ms from now
        return await chat_judge_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=CapturingDriver(),
            request_counter=RequestCounter(max_requests=100),
            chat_session=session,
            max_output_tokens=16,
            sampling=SamplingConfig(),
            benchmark_should_end_time=deadline,
        )

    outputs = asyncio.run(run_test())
    assert len(outputs) == 1  # only turn 1 completed before the deadline


def test_chat_judge_driver_holds_its_slot_until_the_deadline() -> None:
    """A judged session whose next turn falls past the deadline returns at it."""
    session = ChatSession(
        id=0,
        messages=[
            SessionMessage(
                source="user",
                content="i0",
                num_tokens=5,
                delay_until_next_message=60_000,  # 60 s
            ),
            SessionMessage(source="user", content="i1", num_tokens=5),
        ],
    )

    async def run_test() -> tuple[list[RequestFuncOutput], int, int]:
        deadline = time.perf_counter_ns() + 50_000_000  # 50 ms
        outputs = await chat_judge_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=CapturingDriver(),
            request_counter=RequestCounter(max_requests=100),
            chat_session=session,
            max_output_tokens=16,
            sampling=SamplingConfig(),
            benchmark_should_end_time=deadline,
        )
        return outputs, time.perf_counter_ns(), deadline

    outputs, returned_ns, deadline = asyncio.run(run_test())
    assert len(outputs) == 1
    assert returned_ns >= deadline


def test_concurrent_turns_driver_expired_deadline_cancels_without_calling_base() -> (
    None
):
    """A turn that acquires the semaphore after the deadline is cancelled, not forwarded."""
    semaphore = asyncio.Semaphore(10)
    mock_driver = AsyncMock()
    mock_driver.tokenizer = None
    driver = ConcurrentTurnsRequestDriver(
        mock_driver,
        semaphore,
        benchmark_should_end_time=time.perf_counter_ns() - 1,
    )

    output_cls = MagicMock()
    output_cls.return_value = MagicMock()
    inp = MagicMock()
    inp.get_output_type.return_value = output_cls

    asyncio.run(driver.request(inp))

    assert output_cls.call_args.kwargs["cancelled"] is True
    mock_driver.request.assert_not_called()


def _make_prewarmed_session(
    prefix_turns: int = 2, delay_ms: float = 2000.0
) -> ChatSession:
    """4-turn session with delay_ms on the last prefix assistant turn."""
    messages = []
    for i in range(4):
        messages.append(
            SessionMessage(source="user", content=f"U{i}", num_tokens=5)
        )
        delay = delay_ms if i == prefix_turns - 1 else 0.0
        messages.append(
            SessionMessage(
                source="assistant",
                content=f"A{i}",
                num_tokens=5,
                delay_until_next_message=delay if delay > 0 else None,
            )
        )
    return ChatSession(id=0, messages=messages, prefix_turns=prefix_turns)


def test_prewarmed_phase_spread_uses_correct_message() -> None:
    """Phase-spread jitter draws from messages[content_idx-1], not messages[content_idx+1]."""
    sleep_calls: list[float] = []

    async def mock_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def run_test() -> int:
        session = _make_prewarmed_session(prefix_turns=2, delay_ms=2000.0)
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        with patch("asyncio.sleep", side_effect=mock_sleep):
            await chat_session_driver(
                model_id="test",
                api_url="http://localhost:8000/v1/chat/completions",
                request_driver=driver,
                request_counter=counter,
                indexed=IndexedChatSession(0, session),
                max_chat_len=4096,
                sampling=SamplingConfig(),
                seeds=Seeds(0),
            )
        return len(driver.calls)

    total_calls = asyncio.run(run_test())
    assert total_calls == 2  # 2 measured turns
    # The window is the 2000 ms delay on messages[3] (content_idx-1=3).
    u = Seeds(0).first_submit(0).stream().random()
    assert sleep_calls[0] == pytest.approx(u * 2000.0 / 1000)


def test_prewarmed_phase_spread_deadline_skip() -> None:
    """Phase-spread jitter returns early when the sleep would exceed the deadline."""

    async def run_test() -> list[RequestFuncOutput]:
        session = _make_prewarmed_session(prefix_turns=2, delay_ms=5000.0)
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        deadline = time.perf_counter_ns()  # already at deadline
        return await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=counter,
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            benchmark_should_end_time=deadline,
        )

    outputs = asyncio.run(run_test())
    assert outputs == []  # returned before any request


def test_interturn_sleep_deadline_skip() -> None:
    """Inter-turn sleep exceeding the deadline causes early return after turn 1."""

    async def run_test() -> list[RequestFuncOutput]:
        session = ChatSession(
            id=0,
            messages=[
                SessionMessage(source="user", content="Q1", num_tokens=5),
                SessionMessage(
                    source="assistant",
                    content="",
                    num_tokens=5,
                    delay_until_next_message=60_000,  # 60 s
                ),
                SessionMessage(source="user", content="Q2", num_tokens=5),
                SessionMessage(source="assistant", content="", num_tokens=5),
            ],
        )
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        deadline = time.perf_counter_ns() + 1_000_000  # 1 ms from now
        return await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=counter,
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            benchmark_should_end_time=deadline,
        )

    outputs = asyncio.run(run_test())
    assert len(outputs) == 1  # only turn 1 completed before deadline


def test_interturn_sleep_past_deadline_holds_slot_until_deadline() -> None:
    """A session whose next turn falls past the deadline returns at the deadline.

    Returning earlier frees its closed-loop slot for a fresh session's first
    turn, which a run continuing past the deadline would never send.
    """
    hold_ns = 50_000_000  # 50 ms

    async def run_test() -> tuple[list[RequestFuncOutput], int, int]:
        session = ChatSession(
            id=0,
            messages=[
                SessionMessage(source="user", content="Q1", num_tokens=5),
                SessionMessage(
                    source="assistant",
                    content="",
                    num_tokens=5,
                    delay_until_next_message=60_000,  # 60 s
                ),
                SessionMessage(source="user", content="Q2", num_tokens=5),
                SessionMessage(source="assistant", content="", num_tokens=5),
            ],
        )
        deadline = time.perf_counter_ns() + hold_ns
        outputs = await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=CapturingDriver(),
            request_counter=RequestCounter(max_requests=100),
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            benchmark_should_end_time=deadline,
        )
        return outputs, time.perf_counter_ns(), deadline

    outputs, returned_ns, deadline = asyncio.run(run_test())
    assert len(outputs) == 1
    assert returned_ns >= deadline


# ---------------------------------------------------------------------------
# warmup.py: delay-biased session and prefix-turn selection
#
# Note: unit tests for _prefix_delays_ms, _prefix_occupancy_ms, and the
# pick_warmup_population delay/occupancy weighting live in test_warmup.py.
# The tests below only cover chat_session_driver's integration of runtime
# estimates (phase-spread jitter and config wiring).
# ---------------------------------------------------------------------------


def _prewarmed_first_sleep_s(rate_paced: bool, index: int) -> float:
    """Run one pre-warmed session and return the sleep before its first turn.

    prefix_turns=2 → just-completed turn is messages[3] (output 5 tokens,
    delay 10ms). With tpot=1000ms/tok the occupancy window is R + D =
    5000 + 10 ms. The turn 3→4 inter-turn delay (0.01s) is filtered out.
    """
    sleep_calls: list[float] = []

    async def mock_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def run_test() -> None:
        session = _make_4turn_session(prefix_turns=2, delay_ms=10.0)
        counter = RequestCounter(max_requests=100)
        driver = CapturingDriver()
        with patch("asyncio.sleep", side_effect=mock_sleep):
            await chat_session_driver(
                model_id="test",
                api_url="http://localhost:8000/v1/chat/completions",
                request_driver=driver,
                request_counter=counter,
                indexed=IndexedChatSession(index, session),
                max_chat_len=4096,
                sampling=SamplingConfig(),
                seeds=Seeds(0),
                est_ttft_ms=0.0,
                est_tpot_ms=1000.0,
                rate_paced=rate_paced,
            )

    asyncio.run(run_test())
    first = [s for s in sleep_calls if s != pytest.approx(0.01)]
    assert len(first) <= 1, sleep_calls
    return first[0] if first else 0.0


def test_rate_paced_first_turn_waits_its_forward_recurrence_time() -> None:
    """Open loop: the first turn waits uniform[0, R + D] even when R dominates.

    Firing at once for a draw inside R puts R/(R+D) ~ 99.8% of these sessions
    in one burst at t0, so the population's submits arrive at no particular
    rate. Uniform over the window is what makes them arrive at the offered
    one.
    """
    sleeps = [
        _prewarmed_first_sleep_s(rate_paced=True, index=i) for i in range(200)
    ]
    assert all(0.0 <= s <= 5.01 for s in sleeps)
    assert 2.0 < sum(sleeps) / len(sleeps) < 3.0
    assert sum(1 for s in sleeps if s < 0.5) < 40


def test_first_turn_wait_depends_only_on_the_session() -> None:
    """A session waits the same whatever order sessions start in."""
    forward = [
        _prewarmed_first_sleep_s(rate_paced=True, index=i) for i in range(8)
    ]
    backward = [
        _prewarmed_first_sleep_s(rate_paced=True, index=i)
        for i in reversed(range(8))
    ]
    assert backward[::-1] == forward
    assert len(set(forward)) == len(forward)


def test_unpaced_first_turn_fires_at_once_when_generation_dominates() -> None:
    """Closed loop: every session is ready to submit, so the run fills at t0.

    A closed-loop run's ramp-up trim assumes it reaches its concurrency at
    once. Spreading these sessions over the window instead makes each sleep
    while holding its turn slot, so measured load ramps for a whole window.
    """
    sleeps = [
        _prewarmed_first_sleep_s(rate_paced=False, index=i) for i in range(100)
    ]
    # A draw inside the generation part (99.8% of them here) fires at once.
    assert sum(1 for s in sleeps if s == 0.0) >= 95


def test_warmup_runtime_estimates_require_delay_biased() -> None:
    """Setting estimates without --warmup-delay-biased is a config error."""
    with pytest.raises(ValueError, match="warmup-delay-biased"):
        ServingBenchmarkConfig(warmup_delay_estimated_ttft_ms=10.0)

    with pytest.raises(ValueError, match="warmup-delay-biased"):
        ServingBenchmarkConfig(warmup_delay_estimated_tpot_ms=1.0)

    # Valid when paired with the flag.
    cfg = ServingBenchmarkConfig(
        warmup_delay_biased=True,
        warmup_delay_estimated_ttft_ms=10.0,
        warmup_delay_estimated_tpot_ms=1.0,
    )
    assert cfg.warmup_delay_estimated_ttft_ms == 10.0


@pytest.mark.asyncio
async def test_serialized_payload_carries_the_turn_response_format(
    mocker: MockerFixture,
) -> None:
    """The serialized body carries ``response_format`` and clears
    ``ignore_eos``.

    An endpoint that drops the field during serialization would report
    constrained-decoding numbers for requests the server never constrained,
    which the in-memory request cannot catch.
    """
    response_format: ResponseFormat = {"type": "json_object"}
    request_input = make_request_input(
        "http://localhost:8000/v1/chat/completions",
        prompt=[
            ChatMessage(role="user", content=[TextContentBlock(text="hi")])
        ],
        max_tokens=16,
        response_format=response_format,
    )
    client = mock_chat_stream(
        mocker, [b'data: {"choices": [{"delta": {"content": "{}"}}]}\n\n']
    )

    await OpenAIChatCompletionsRequestDriver(session=client).request(
        request_input
    )

    payload = sent_json(client.post)
    assert payload["response_format"] == response_format
    assert not payload["ignore_eos"]


def test_chat_session_driver_sends_each_turns_own_tools() -> None:
    """A turn's tools go out on that turn and no other.

    Reassigned every turn like ``response_format``: the session reuses one
    ``RequestFuncInput``, so a turn with tools would otherwise leak them onto
    the tool-free turns after it. Tools leave ``ignore_eos`` as drawn.
    """
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    driver = _SnapshottingDriver(
        lambda request: (request.tools, request.ignore_eos)
    )

    async def run_test() -> None:
        messages = [
            SessionMessage(source="user", content="one", num_tokens=5),
            SessionMessage(source="assistant", content="", num_tokens=5),
            SessionMessage(
                source="user", content="two", num_tokens=5, tools=tools
            ),
            SessionMessage(source="assistant", content="", num_tokens=5),
            SessionMessage(source="user", content="three", num_tokens=5),
            SessionMessage(source="assistant", content="", num_tokens=5),
        ]
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, ChatSession(id=0, messages=messages)),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())

    assert driver.sent == [(None, True), (tools, True), (None, True)]


def _chat_input(tools: list[dict[str, object]] | None) -> RequestFuncInput:
    return make_request_input(
        "http://localhost:8000/v1/chat/completions",
        prompt=[
            ChatMessage(role="user", content=[TextContentBlock(text="hi")])
        ],
        max_tokens=16,
        ignore_eos=True,
        tools=tools,
    )


_TOOL_CALL_CHUNK = (
    b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c0",'
    b' "type": "function", "function": {"name": "read_file",'
    b' "arguments": "{}"}}]}}]}\n\n'
)


@pytest.mark.asyncio
async def test_serialized_payload_carries_tools_and_flags_a_tool_call(
    mocker: MockerFixture,
) -> None:
    """The serialized body carries ``tools``, and a streamed tool call is
    recorded against the request that offered them.

    Checked on the wire because a mix that never reaches the payload would
    report tool-calling numbers for requests the server saw as plain chat.
    """
    tools: list[dict[str, object]] = [
        {"type": "function", "function": {"name": "read_file"}}
    ]
    client = mock_chat_stream(mocker, [_TOOL_CALL_CHUNK])

    output = await OpenAIChatCompletionsRequestDriver(session=client).request(
        _chat_input(tools)
    )

    payload = sent_json(client.post)
    assert payload["tools"] == tools
    assert output.success
    assert output.tools_offered
    assert output.tool_call_returned


@pytest.mark.asyncio
async def test_plain_answer_to_offered_tools_is_not_a_tool_call(
    mocker: MockerFixture,
) -> None:
    client = mock_chat_stream(
        mocker, [b'data: {"choices": [{"delta": {"content": "done"}}]}\n\n']
    )
    output = await OpenAIChatCompletionsRequestDriver(session=client).request(
        _chat_input([{"type": "function", "function": {"name": "read_file"}}])
    )
    assert output.tools_offered
    assert not output.tool_call_returned


@pytest.mark.asyncio
async def test_request_without_tools_is_not_counted_as_offering_them(
    mocker: MockerFixture,
) -> None:
    client = mock_chat_stream(
        mocker, [b'data: {"choices": [{"delta": {"content": "done"}}]}\n\n']
    )
    output = await OpenAIChatCompletionsRequestDriver(session=client).request(
        _chat_input(None)
    )
    assert "tools" not in sent_json(client.post)
    assert not output.tools_offered


def _mock_chat_turns(mocker: MockerFixture) -> MagicMock:
    """Patches aiohttp so every chat POST streams one short reply.

    Unlike ``mock_chat_stream``, each call gets its own response, so a
    multi-turn session can send several turns through the real driver.
    Returns the mocked client, whose ``post`` records each body sent.
    """
    mocker.patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    client = mocker.MagicMock()

    def post(*, url: str, data: bytes, headers: Any) -> Any:
        response = mocker.AsyncMock()
        response.status = 200
        response.content = StreamBody(
            [
                b'data: {"choices": [{"delta": {"content": "ok"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]
        )
        ctx = mocker.AsyncMock()
        ctx.__aenter__ = mocker.AsyncMock(return_value=response)
        ctx.__aexit__ = mocker.AsyncMock(return_value=None)
        return ctx

    client.post = mocker.Mock(side_effect=post)
    return client


class _RecordingChatDriver(OpenAIChatCompletionsRequestDriver):
    """Posts through the real driver and records the body it used to build.

    The session samples with an empty ``SamplingConfig``, so only the fields
    below reach the body.
    """

    def __init__(self, session: Any) -> None:
        super().__init__(session=session)
        self.dumped: list[dict[str, Any]] = []

    async def request(
        self, request_func_input: BaseRequestFuncInput
    ) -> RequestFuncOutput:
        assert isinstance(request_func_input, RequestFuncInput)
        assert isinstance(request_func_input.prompt, list)
        payload: dict[str, Any] = {
            "model": request_func_input.model,
            "messages": [
                m.model_dump(exclude_none=True)
                for m in request_func_input.prompt
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": request_func_input.ignore_eos,
        }
        if request_func_input.max_tokens is not None:
            payload["max_tokens"] = request_func_input.max_tokens
        if request_func_input.response_format is not None:
            payload["response_format"] = request_func_input.response_format
        if request_func_input.tools:
            payload["tools"] = request_func_input.tools
        self.dumped.append(payload)
        return await super().request(request_func_input)


def _run_session(session: ChatSession, driver: RequestDriver) -> None:
    async def run() -> None:
        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(max_requests=10),
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run())


def test_multiturn_bodies_are_the_dumped_history(mocker: MockerFixture) -> None:
    """Sending cached message bytes must not change what the server reads.

    Turn images and tools ride on history messages rather than on the request,
    so they are the parts a cache of the earlier turns could drop.
    """
    client = _mock_chat_turns(mocker)
    image: OpenAIImage = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,AAAA"},
    }
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    session = _make_4turn_session(delay_ms=0.0)
    session.messages[0].images.append(image)
    session.messages[2].tools = tools

    driver = _RecordingChatDriver(session=client)
    _run_session(session, driver)

    bodies = sent_bodies(client.post)
    assert len(bodies) == 4
    assert bodies == driver.dumped
    assert any("tools" in body for body in bodies)
    assert any(image in body["messages"][0]["content"] for body in bodies)
    # The body is pre-serialised, so the content type comes from the header.
    assert client.post.call_args.kwargs["headers"]["Content-Type"] == (
        "application/json"
    )


def test_multiturn_history_dumps_each_message_once(
    mocker: MockerFixture,
) -> None:
    """A turn pays for the message it adds, not for the history it resends."""
    client = _mock_chat_turns(mocker)
    dumps = mocker.spy(ChatMessage, "model_dump")

    _run_session(
        _make_4turn_session(delay_ms=0.0),
        OpenAIChatCompletionsRequestDriver(session=client),
    )

    assert len(client.post.call_args_list) == 4
    # The four user turns and the three replies they drew, each dumped by the
    # turn that first sent it. Re-dumping every turn would be 1+3+5+7.
    assert dumps.call_count == 7


@pytest.mark.asyncio
async def test_atom_tool_call_response_is_a_success_and_flagged(
    mocker: MockerFixture,
) -> None:
    """ATOM answers non-streaming. A response that is only a tool call must
    still count as content, and be recorded as a call."""
    mocker.patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    client = mocker.MagicMock()
    response = mocker.AsyncMock()
    response.status = 200
    response.json = mocker.AsyncMock(
        return_value={
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c0",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "a.py"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"ttft_s": 0.1, "latency_s": 0.5, "completion_tokens": 8},
        }
    )
    post_ctx = mocker.AsyncMock()
    post_ctx.__aenter__ = mocker.AsyncMock(return_value=response)
    post_ctx.__aexit__ = mocker.AsyncMock(return_value=None)
    client.post = mocker.Mock(return_value=post_ctx)

    output = await OpenAIChatCompletionsRequestDriver(
        session=client, backend="atom"
    ).request(
        _chat_input([{"type": "function", "function": {"name": "read_file"}}])
    )

    assert output.success, output.error
    assert output.generated_text == 'read_file{"path": "a.py"}'
    assert output.tools_offered
    assert output.tool_call_returned
    # A byte body sets no content type of its own, on this path either.
    assert (
        client.post.call_args.kwargs["headers"]["Content-Type"]
        == "application/json"
    )


def test_prefix_turn_images_reach_the_wire() -> None:
    """An image on a locally-replayed prefix turn is still sent.

    The prefix loop builds those turns without a round-trip, but splices their
    images into the history the first measured turn carries, so
    `--image-turn first` needs no help on a warmed session. A response_format
    is a per-request field the prefix loop never sets, which is why
    `move_first_turn_response_format` moves it to the first sent turn.
    """
    driver = CapturingDriver()

    image: OpenAIImage = {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,AAAA"},
    }

    async def run_test() -> None:
        session = _make_4turn_session(prefix_turns=2, delay_ms=0.0)
        # The first user turn is inside the replayed prefix (prefix_turns=2).
        session.messages[0].images.append(image)

        await chat_session_driver(
            model_id="test-model",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=driver,
            request_counter=RequestCounter(
                max_requests=10, total_sent_requests=0
            ),
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run_test())

    assert driver.calls, "expected at least one measured turn"
    first_prompt = driver.calls[0].prompt
    assert isinstance(first_prompt, list)
    image_blocks = [
        block
        for message in first_prompt
        for block in message.content
        if isinstance(block, ImageContentBlock)
    ]
    assert image_blocks, (
        "the prefix turn's image must appear in the history the first measured"
        " turn sends"
    )
    assert image_blocks[0].image_url.url == "data:image/jpeg;base64,AAAA"


@pytest.mark.parametrize("with_tools", [False, True])
def test_prerun_preserves_measured_tools_and_history(with_tools: bool) -> None:
    session = _make_4turn_session(prefix_turns=2, delay_ms=0)
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    for message in session.messages:
        if message.source == "user":
            message.tools = tools if with_tools else None
    warmup = CapturingDriver()
    measured = CapturingDriver()

    async def run() -> None:
        await prerun_warmup_turns(
            sessions=[session],
            request_driver=warmup,
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            max_chat_len=4096,
            sampling=SamplingConfig(),
            max_concurrency=1,
            disable_tqdm=True,
        )
        await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=measured,
            request_counter=RequestCounter(max_requests=1),
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
        )

    asyncio.run(run())
    assert warmup.calls[0].is_cache_warmup
    assert not measured.calls[0].is_cache_warmup
    assert warmup.calls[0].tools == measured.calls[0].tools
    assert warmup.calls[0].tools == (tools if with_tools else None)
    assert warmup.calls[0].prompt == measured.calls[0].prompt[:3]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("is_chat", [False, True])
def test_prime_shared_contexts_seeds_distinct_tool_variants(
    mixed: bool,
    is_chat: bool,
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    sessions = [_make_4turn_session(delay_ms=0) for _ in range(3)]
    for index, session in enumerate(sessions):
        for message in session.messages:
            if message.source == "user":
                message.tools = None if mixed and index == 0 else tools
    driver = CapturingDriver()
    samples = (
        ChatSamples(chat_sessions=sessions)
        if is_chat
        else RequestSamples(
            requests=[
                SampledRequest(
                    prompt_formatted="shared body",
                    prompt_len=2,
                    output_len=1,
                    encoded_images=[],
                    ignore_eos=True,
                    tools=session.messages[0].tools,
                )
                for session in sessions
            ]
        )
    )
    samples.shared_contexts = [SharedContext(text="shared", num_tokens=1)]
    asyncio.run(
        prime_shared_contexts(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            samples=samples,
            request_driver=driver,
            sampling=SamplingConfig(),
            max_concurrency=1,
            disable_tqdm=True,
        )
    )
    assert len(driver.calls) == (2 if mixed else 1)
    assert all(call.is_cache_warmup for call in driver.calls)
    assert [call.tools for call in driver.calls] == (
        [None, tools] if mixed else [tools]
    )
    for call in driver.calls:
        if is_chat:
            assert not isinstance(call.prompt, str)
            assert call.prompt[0].content == [TextContentBlock(text="shared")]
        else:
            assert call.prompt == "shared"


@pytest.mark.parametrize("max_output_len", [None, 3])
def test_max_output_len_caps_measured_and_prerun_turns(
    max_output_len: int | None,
) -> None:
    session = _make_4turn_session(prefix_turns=1, delay_ms=0)
    warmup = CapturingDriver()
    max_tokens: list[int | None] = []

    class _RecordingDriver(CapturingDriver):
        async def request(
            self, request_func_input: BaseRequestFuncInput
        ) -> RequestFuncOutput:
            # The driver reuses one input per session, so read it per call.
            assert isinstance(request_func_input, RequestFuncInput)
            max_tokens.append(request_func_input.max_tokens)
            return await super().request(request_func_input)

    measured = _RecordingDriver()

    async def run() -> None:
        await prerun_warmup_turns(
            sessions=[session],
            request_driver=warmup,
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            max_chat_len=4096,
            sampling=SamplingConfig(),
            max_concurrency=1,
            disable_tqdm=True,
            max_output_len=max_output_len,
        )
        await chat_session_driver(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            request_driver=measured,
            request_counter=RequestCounter(max_requests=10),
            indexed=IndexedChatSession(0, session),
            max_chat_len=4096,
            sampling=SamplingConfig(),
            seeds=Seeds(0),
            max_output_len=max_output_len,
        )

    asyncio.run(run())
    expected = max_output_len or 5
    assert warmup.calls[0].max_tokens == expected
    assert max_tokens and all(n == expected for n in max_tokens)


@pytest.mark.parametrize(
    ("api_url", "expected_variants"),
    [
        # [] and None both go on the wire as no tools.
        ("http://localhost:8000/v1/chat/completions", 2),
        # The completions driver never sends tools.
        ("http://localhost:8000/v1/completions", 1),
    ],
)
def test_prime_shared_contexts_collapses_identical_tool_variants(
    api_url: str, expected_variants: int
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    requests = [
        SampledRequest(
            prompt_formatted="shared body",
            prompt_len=2,
            output_len=1,
            encoded_images=[],
            ignore_eos=True,
            tools=request_tools,
        )
        for request_tools in (None, [], tools)
    ]
    samples = RequestSamples(requests=requests)
    samples.shared_contexts = [SharedContext(text="shared", num_tokens=1)]
    driver = CapturingDriver()
    asyncio.run(
        prime_shared_contexts(
            model_id="test",
            api_url=api_url,
            samples=samples,
            request_driver=driver,
            sampling=SamplingConfig(),
            max_concurrency=1,
            disable_tqdm=True,
        )
    )
    assert len(driver.calls) == expected_variants
    assert driver.calls[0].tools is None
