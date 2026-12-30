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
"""Unit tests for parsing a model's text stream into structured chunks.

These exercise the reasoning/text/tool-call split directly (no runtime). There
is only one parse path -- incremental -- so every case is fed at several chunk
sizes, from the whole string at once down to one character at a time, which is
what covers partial-marker holdback across chunk boundaries.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import cast

import pytest
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIReasoningChunk,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAIToolCall,
    RawTextChunk,
)
from max.experimental.cascade.pipelines.chat_parser import (
    ChatChunkParser,
    ChatParserConfig,
    ChatParserWorker,
    _StopStrings,
)
from max.pipelines.architectures.kimi_k3_modulev3.reasoning import (
    KimiK3ReasoningParser,
)
from max.pipelines.lib import tool_parsing
from max.pipelines.lib.tool_parsing import partial_tag_overlap
from max.pipelines.modeling.types import (
    ParsedToolCallDelta,
    ParsedToolResponse,
)

REASONING_CONFIG = ChatParserConfig(
    reasoning_start="<think>", reasoning_end="</think>"
)
TOOL_CONFIG = ChatParserConfig(tool_parser="echo")
FULL_CONFIG = ChatParserConfig(
    reasoning_start="<think>",
    reasoning_end="</think>",
    tool_parser="echo",
)

# Whole string, then progressively finer splits down to one character.
CHUNK_SIZES = [1000, 7, 5, 3, 2, 1]


def _parse(
    text: str,
    config: ChatParserConfig,
    chunk_size: int = 1000,
    tool_schemas: Mapping[str, dict[str, object]] | None = None,
) -> list[GenAIChunk]:
    """Feed ``text`` through the parser in ``chunk_size`` slices."""
    parser = ChatChunkParser(config, tool_schemas)
    chunks: list[GenAIChunk] = []
    for i in range(0, len(text), chunk_size):
        chunks.extend(parser.feed(text[i : i + chunk_size]))
    chunks.extend(parser.finish())
    return chunks


def _text(chunks: list[GenAIChunk]) -> str:
    return "".join(c.text for c in chunks if isinstance(c, GenAITextChunk))


def _reasoning(chunks: list[GenAIChunk]) -> str:
    return "".join(c.text for c in chunks if isinstance(c, GenAIReasoningChunk))


def _tool_calls(chunks: list[GenAIChunk]) -> dict[int, dict[str, str]]:
    """Reassemble streamed tool-call fragments into ``{index: {name, args}}``."""
    calls: dict[int, dict[str, str]] = {}
    for chunk in chunks:
        if not isinstance(chunk, GenAIToolCall):
            continue
        call = calls.setdefault(chunk.index, {"name": "", "arguments": ""})
        if chunk.name:
            call["name"] = chunk.name
        if chunk.arguments:
            call["arguments"] += chunk.arguments
    return calls


# --------------------------------------------------------------------------- #
# Reasoning
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_reasoning_split(chunk_size: int) -> None:
    chunks = _parse(
        "<think>weigh options</think>The answer is 42.",
        REASONING_CONFIG,
        chunk_size,
    )
    assert _reasoning(chunks) == "weigh options", [
        type(c).__name__ + ":" + repr(getattr(c, "text", "")) for c in chunks
    ]
    assert _text(chunks) == "The answer is 42."
    assert _tool_calls(chunks) == {}


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_reasoning_without_opening_tag(chunk_size: int) -> None:
    config = ChatParserConfig(
        reasoning_end="</think>", starts_in_reasoning=True
    )
    chunks = _parse("hidden thoughts</think>hello", config, chunk_size)
    assert _reasoning(chunks) == "hidden thoughts"
    assert _text(chunks) == "hello"


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_no_reasoning_markers_is_all_text(chunk_size: int) -> None:
    chunks = _parse("just content", REASONING_CONFIG, chunk_size)
    assert _reasoning(chunks) == ""
    assert _text(chunks) == "just content"


def test_unterminated_reasoning_flushes_as_reasoning() -> None:
    chunks = _parse("<think>still thinking", REASONING_CONFIG)
    assert _reasoning(chunks) == "still thinking"
    assert _text(chunks) == ""


# --------------------------------------------------------------------------- #
# Tool calls
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_single_tool_call(chunk_size: int) -> None:
    chunks = _parse(
        'Sure!<tool_call>get_weather\n{"city": "SF"}</tool_call>',
        TOOL_CONFIG,
        chunk_size,
    )
    assert _text(chunks) == "Sure!"
    calls = _tool_calls(chunks)
    assert calls[0]["name"] == "get_weather"
    assert json.loads(calls[0]["arguments"]) == {"city": "SF"}


def test_tool_call_opener_carries_id_once() -> None:
    chunks = _parse(
        '<tool_call>fn\n{"a": 1}</tool_call>', TOOL_CONFIG, chunk_size=1
    )
    tool_chunks = [c for c in chunks if isinstance(c, GenAIToolCall)]
    ids = [c.id for c in tool_chunks if c.id is not None]
    assert len(ids) == 1
    assert ids[0].startswith("call_")
    # Only the opener names the tool; the rest are argument fragments.
    assert [c.name for c in tool_chunks if c.name is not None] == ["fn"]


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_multiple_tool_calls(chunk_size: int) -> None:
    chunks = _parse(
        '<tool_call>a\n{"x": 1}</tool_call><tool_call>b\n{"y": 2}</tool_call>',
        TOOL_CONFIG,
        chunk_size,
    )
    calls = _tool_calls(chunks)
    assert calls[0]["name"] == "a"
    assert calls[1]["name"] == "b"
    assert json.loads(calls[0]["arguments"]) == {"x": 1}
    assert json.loads(calls[1]["arguments"]) == {"y": 2}


def test_tool_markers_are_not_parsed_without_tool_parser() -> None:
    chunks = _parse("<tool_call>a\n{}</tool_call>", ChatParserConfig())
    assert _text(chunks) == "<tool_call>a\n{}</tool_call>"
    assert _tool_calls(chunks) == {}


def test_tool_markers_are_not_parsed_when_no_tools_offered() -> None:
    # A request that offers no tools disables the parser, so a stray marker in
    # ordinary prose stays ordinary prose.
    parser = ChatChunkParser(TOOL_CONFIG, tools_offered=False)
    chunks = parser.feed("<tool_call>a\n{}</tool_call>") + parser.finish()
    assert _text(chunks) == "<tool_call>a\n{}</tool_call>"
    assert _tool_calls(chunks) == {}


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_tool_choice_none_drops_the_calls_and_their_markup(
    chunk_size: int,
) -> None:
    # tool_choice "none" with tools declared: the call is parsed, so its
    # markup stays out of the content, and dropped, as on the FormatSpec path.
    parser = ChatChunkParser(TOOL_CONFIG, report_tool_calls=False)
    text = 'Sure. <tool_call>lookup\n{"q": 1}</tool_call>'
    chunks: list[GenAIChunk] = []
    for i in range(0, len(text), chunk_size):
        chunks.extend(parser.feed(text[i : i + chunk_size], 1))
    chunks.extend(parser.finish())
    assert _text(chunks) == "Sure. "
    assert _tool_calls(chunks) == {}
    # The dropped call's tokens still count toward usage.
    assert sum(
        chunk.num_tokens
        for chunk in chunks
        if isinstance(chunk, GenAITextChunk)
    ) == len(range(0, len(text), chunk_size))


# --------------------------------------------------------------------------- #
# Reasoning + tool calls together
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_reasoning_then_tool_calls(chunk_size: int) -> None:
    text = (
        "<think>need the weather</think>"
        'On it.<tool_call>get_weather\n{"city": "SF"}</tool_call>'
        '<tool_call>get_time\n{"tz": "PST"}</tool_call>'
    )
    chunks = _parse(text, FULL_CONFIG, chunk_size)
    assert _reasoning(chunks) == "need the weather"
    assert _text(chunks) == "On it."
    calls = _tool_calls(chunks)
    assert calls[0]["name"] == "get_weather"
    assert calls[1]["name"] == "get_time"
    assert json.loads(calls[0]["arguments"]) == {"city": "SF"}
    assert json.loads(calls[1]["arguments"]) == {"tz": "PST"}


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_nested_json_arguments_survive_chunking(chunk_size: int) -> None:
    text = (
        "<think>reason</think>prefix "
        '<tool_call>fn\n{"a": [1, 2, 3], "b": {"c": true}}</tool_call>'
    )
    chunks = _parse(text, FULL_CONFIG, chunk_size)
    assert _reasoning(chunks) == "reason"
    assert _text(chunks) == "prefix "
    calls = _tool_calls(chunks)
    assert calls[0]["name"] == "fn"
    assert json.loads(calls[0]["arguments"]) == {
        "a": [1, 2, 3],
        "b": {"c": True},
    }


def test_trailing_delta_with_no_chunk_is_still_counted() -> None:
    """A final delta that yields no chunk does not lose its tokens.

    Both the stripped ``</think>`` and the text-free EOS leave nothing to hang
    a count on, so the two tokens ride out together on an empty chunk.
    """
    parser = ChatChunkParser(REASONING_CONFIG)
    chunks = parser.feed("<think>reason", 4)
    chunks.extend(parser.feed("</think>", 1))
    # Stands in for the detokenizer's text-free EOS chunk.
    chunks.extend(parser.feed("", 1))
    chunks.extend(parser.finish())

    assert chunks == [
        GenAIReasoningChunk(text="reason", num_tokens=4),
        GenAITextChunk(text="", num_tokens=2),
    ]


# --------------------------------------------------------------------------- #
# Stop strings
# --------------------------------------------------------------------------- #


def _stop(
    text: str, stops: list[str], chunk_size: int = 1000
) -> tuple[list[str], bool]:
    """Feed ``text`` to ``_StopStrings`` in slices until it matches."""
    matcher = _StopStrings(stops)
    emitted = []
    for i in range(0, len(text), chunk_size):
        emitted.append(matcher.feed(text[i : i + chunk_size]))
        if matcher.matched:
            return emitted, True
    emitted.append(matcher.finish())
    return emitted, False


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_stop_string_cuts_the_text_before_it(chunk_size: int) -> None:
    emitted, matched = _stop("The answer is 42.\nQ: next", ["Q:"], chunk_size)
    assert matched
    assert "".join(emitted) == "The answer is 42.\n"
    # A prefix of the stop string is held back, never emitted then retracted.
    assert all("Q" not in piece for piece in emitted)


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_earliest_stop_string_wins(chunk_size: int) -> None:
    emitted, matched = _stop("hello world", ["world", "lo"], chunk_size)
    assert matched
    assert "".join(emitted) == "hel"


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_unfinished_stop_prefix_is_emitted_at_the_end(chunk_size: int) -> None:
    emitted, matched = _stop("ends with Q", ["Q:"], chunk_size)
    assert not matched
    assert "".join(emitted) == "ends with Q"


def test_empty_stop_string_matches_nothing() -> None:
    emitted, matched = _stop("text", ["", "zzz"])
    assert not matched
    assert "".join(emitted) == "text"


def _parse_stream(
    text: str,
    config: ChatParserConfig,
    stops: list[str],
    chunk_size: int = 1000,
) -> list[GenAIChunk]:
    """Drive the parser worker's stream the way the pipelines do."""

    async def deltas() -> AsyncIterator[RawTextChunk]:
        for i in range(0, len(text), chunk_size):
            yield RawTextChunk(text=text[i : i + chunk_size], num_tokens=1)

    worker = ChatParserWorker(config)

    # ``worker_method`` types a stream as an awaited handle, but calling the
    # generator directly yields the async iterator itself.
    stream = cast(
        AsyncIterator[GenAIChunk],
        worker.parse_stream(deltas(), [], "auto", stops, 0, False),
    )

    async def collect() -> list[GenAIChunk]:
        return [chunk async for chunk in stream]

    return asyncio.run(collect())


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_parse_stream_emits_text_held_back_for_a_stop(chunk_size: int) -> None:
    """A prefix of a stop string that never completes still reaches the client."""
    chunks = _parse_stream("ends with Q", REASONING_CONFIG, ["Q:"], chunk_size)
    assert _text(chunks) == "ends with Q"
    assert _reasoning(chunks) == ""


def test_parse_stream_closes_its_upstream_at_a_stop() -> None:
    """A stop match ends the model's stream now, not when the request ends."""
    closed: list[bool] = []

    async def endless() -> AsyncIterator[RawTextChunk]:
        try:
            while True:
                yield RawTextChunk(text="ab", num_tokens=1)
        finally:
            closed.append(True)

    stream = cast(
        AsyncIterator[GenAIChunk],
        ChatParserWorker(REASONING_CONFIG).parse_stream(
            endless(), [], "auto", ["b"], 0, False
        ),
    )

    async def collect() -> tuple[str, list[bool]]:
        text = _text([chunk async for chunk in stream])
        return text, list(closed)

    assert asyncio.run(collect()) == ("a", [True])


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_parse_stream_stops_inside_reasoning(chunk_size: int) -> None:
    """A match inside a reasoning span ends the response mid-thought.

    MAX Serve behaves the same way; this pins it for cascade.
    """
    start = REASONING_CONFIG.reasoning_start
    chunks = _parse_stream(
        f"{start}weigh optionsQ: next", REASONING_CONFIG, ["Q:"], chunk_size
    )
    assert _reasoning(chunks) == "weigh options"
    assert _text(chunks) == ""


def test_parse_stream_passes_the_metadata_packet_through() -> None:
    """The detokenizer's metadata packet reaches the formatter as it is."""
    metadata = GenAIStreamMetadata(cached_prompt_tokens=7)

    async def deltas() -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        yield RawTextChunk(text="hi", num_tokens=1)
        yield metadata

    stream = cast(
        AsyncIterator[GenAIChunk],
        ChatParserWorker(REASONING_CONFIG).parse_stream(
            deltas(), [], "auto", None, 9, False
        ),
    )

    async def collect() -> list[GenAIChunk]:
        return [chunk async for chunk in stream]

    chunks = asyncio.run(collect())
    assert _text(chunks) == "hi"
    assert [c for c in chunks if isinstance(c, GenAIStreamMetadata)] == [
        metadata
    ]


# --------------------------------------------------------------------------- #
# Kimi K3 frames
# --------------------------------------------------------------------------- #

K3_CONFIG = ChatParserConfig(
    reasoning_start=KimiK3ReasoningParser.REASONING_START_PATTERN,
    reasoning_end=KimiK3ReasoningParser.REASONING_END_PATTERN,
    drop=KimiK3ReasoningParser.DROP_PATTERN,
    # The prompt opens the first think frame.
    starts_in_reasoning=True,
)


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_kimi_k3_frames_stay_out_of_reasoning_and_content(
    chunk_size: int,
) -> None:
    """K3 frames are text, and a think tag can carry attributes. Every frame
    is dropped, and only a think frame moves text between reasoning and
    content, so the frame name alone in prose is not a marker."""
    reply = (
        "Plan it.<|close|>think<|sep|><|open|>response<|sep|>"
        "I think so. <|close|>response<|sep|>"
        '<|open|>think effort="high" budget="8"<|sep|>Check.'
        "<|close|>think<|sep|><|open|>response<|sep|>Done."
        "<|close|>response<|sep|><|end_of_msg|>"
    )
    ordered: list[tuple[type, str]] = []
    for chunk in _parse(reply, K3_CONFIG, chunk_size):
        assert isinstance(chunk, (GenAITextChunk, GenAIReasoningChunk))
        if ordered and ordered[-1][0] is type(chunk):
            ordered[-1] = (type(chunk), ordered[-1][1] + chunk.text)
        elif chunk.text:
            ordered.append((type(chunk), chunk.text))
    assert ordered == [
        (GenAIReasoningChunk, "Plan it."),
        (GenAITextChunk, "I think so. "),
        (GenAIReasoningChunk, "Check."),
        (GenAITextChunk, "Done."),
    ]


def test_a_malformed_kimi_k3_frame_is_held_back_only_so_far() -> None:
    """A partial frame holds text back, but a bounded amount: past the
    grammar's bounds it is text again."""
    parser = ChatChunkParser(
        K3_CONFIG.model_copy(update={"starts_in_reasoning": False})
    )
    assert parser.feed('a<|open|>think k="') == [GenAITextChunk(text="a")]
    assert _text(parser.feed("v" * 300)) == '<|open|>think k="' + "v" * 300


# --------------------------------------------------------------------------- #
# Reasoning that interrupts tool calls
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_reasoning_ends_an_open_tool_region(chunk_size: int) -> None:
    """A flat grammar's region runs to the end of the turn, but reasoning
    still interrupts it, and the call it cut off does not swallow the next."""
    text = "<tool_call>a\n{}<think>x</think>Back. <tool_call>b\n{}</tool_call>"
    chunks = _parse(text, FULL_CONFIG, chunk_size)
    assert _reasoning(chunks) == "x"
    assert _text(chunks) == "Back. "
    assert _tool_calls(chunks) == {
        0: {"name": "a", "arguments": "{}"},
        1: {"name": "b", "arguments": "{}"},
    }


class _SchemaReportingToolParser:
    """Reports in each call whether it has its tool's schema, which a reset
    clears."""

    CALL_BEGIN = "<tool_call>"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._schemas: dict[str, dict[str, object]] = {}
        self._buffer = ""
        self._index = 0

    def set_streaming_tool_schemas(
        self, schemas: Mapping[str, dict[str, object]]
    ) -> None:
        self._schemas = dict(schemas)

    def parse_complete(self, response: str) -> ParsedToolResponse:
        return ParsedToolResponse(content=response, tool_calls=[])

    def parse_delta(self, delta: str) -> list[ParsedToolCallDelta] | None:
        self._buffer += delta
        if "</tool_call>" not in self._buffer:
            return []
        body, _, self._buffer = self._buffer.partition("</tool_call>")
        name = body.removeprefix(self.CALL_BEGIN)
        self._index += 1
        return [
            ParsedToolCallDelta(
                index=self._index - 1,
                name=name,
                arguments=json.dumps({"schema": name in self._schemas}),
            )
        ]


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_tool_schemas_survive_a_reasoning_reset(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    """Reasoning resets the tool parser, which then needs the request's
    schemas again, and numbers its calls after the earlier ones."""
    monkeypatch.setitem(
        tool_parsing._TOOL_PARSERS, "schema_report", _SchemaReportingToolParser
    )
    config = FULL_CONFIG.model_copy(update={"tool_parser": "schema_report"})
    text = "<tool_call>a</tool_call><think>x</think><tool_call>b</tool_call>"
    schemas: dict[str, dict[str, object]] = {
        "a": {"type": "object"},
        "b": {"type": "object"},
    }
    chunks = _parse(text, config, chunk_size, schemas)
    assert _reasoning(chunks) == "x"
    assert _tool_calls(chunks) == {
        0: {"name": "a", "arguments": '{"schema": true}'},
        1: {"name": "b", "arguments": '{"schema": true}'},
    }


class _RegionlessToolParser:
    """Declares no region markers, so it reads all of the content."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._buffer = ""
        self._index = 0
        self._seen_tool_call = False

    def set_streaming_tool_schemas(
        self, schemas: Mapping[str, dict[str, object]]
    ) -> None:
        pass

    def parse_complete(self, response: str) -> ParsedToolResponse:
        return ParsedToolResponse(content=response, tool_calls=[])

    def parse_delta(self, delta: str) -> list[ParsedToolCallDelta] | None:
        self._buffer += delta
        deltas: list[ParsedToolCallDelta] = []
        while True:
            start = self._buffer.find("<call>")
            if start == -1:
                hold = partial_tag_overlap(self._buffer, "<call>")
                emit = self._buffer[: len(self._buffer) - hold]
                self._buffer = self._buffer[len(self._buffer) - hold :]
                if emit and not self._seen_tool_call:
                    deltas.append(ParsedToolCallDelta(index=0, content=emit))
                break
            if start > 0 and not self._seen_tool_call:
                deltas.append(
                    ParsedToolCallDelta(index=0, content=self._buffer[:start])
                )
            self._buffer = self._buffer[start:]
            end = self._buffer.find("</call>")
            if end == -1:
                break
            name = self._buffer[len("<call>") : end]
            self._buffer = self._buffer[end + len("</call>") :]
            self._seen_tool_call = True
            self._index += 1
            deltas.append(
                ParsedToolCallDelta(
                    index=self._index - 1, name=name, arguments="{}"
                )
            )
        if deltas:
            return deltas
        return [] if self._seen_tool_call or self._buffer else None


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_reasoning_keeps_content_a_regionless_tool_parser_holds(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    monkeypatch.setitem(
        tool_parsing._TOOL_PARSERS, "regionless", _RegionlessToolParser
    )
    config = FULL_CONFIG.model_copy(update={"tool_parser": "regionless"})
    chunks = _parse("see <ca<think>x</think>ll it", config, chunk_size)
    assert _reasoning(chunks) == "x"
    assert _text(chunks) == "see <call it"
    assert not _tool_calls(chunks)
