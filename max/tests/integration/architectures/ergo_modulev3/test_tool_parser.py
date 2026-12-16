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
"""Ergo's tool parser, and its grammar over a stand-in vocabulary."""

from __future__ import annotations

import json
import uuid
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from max._core import xgrammar as xgr
from max.pipelines.architectures.ergo_modulev3.reasoning import (
    ErgoReasoningParser,
)
from max.pipelines.architectures.ergo_modulev3.tokenizer import ErgoTokenizer
from max.pipelines.architectures.ergo_modulev3.tool_parser import (
    ErgoToolParser,
)
from max.pipelines.context.context import (
    GrammarEnforcementState,
    StructuredOutputRegionDelimiters,
)
from max.pipelines.context.exceptions import InputError
from max.pipelines.lib.pipeline_variants.utils import StructuredOutputHelper
from max.pipelines.lib.tool_parsing import generate_call_id
from max.pipelines.modeling.types import (
    ParsedToolCall,
    ParsedToolCallDelta,
    ParsedToolResponse,
)
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

BEGIN = "<ctrl3>"
END = "<ctrl4>"


def frame(name: str, arguments: object) -> str:
    """Returns one call as the chat template writes it."""
    payload = {"name": name, "arguments": arguments}
    return BEGIN + json.dumps(payload, separators=(",", ":")) + END


def stream(
    chunks: list[str], parser: ErgoToolParser | None = None
) -> tuple[str, dict[int, dict[str, str]], list[ParsedToolCallDelta]]:
    """Streams ``chunks`` and returns the content, the calls and the deltas."""
    parser = parser or ErgoToolParser()
    content = ""
    calls: dict[int, dict[str, str]] = {}
    deltas: list[ParsedToolCallDelta] = []
    for chunk in chunks:
        result = parser.parse_delta(chunk)
        if result is None:
            content += chunk
            continue
        for delta in result:
            deltas.append(delta)
            if delta.content:
                content += delta.content
                continue
            call = calls.setdefault(
                delta.index, {"id": "", "name": "", "arguments": ""}
            )
            call["id"] += delta.id or ""
            call["name"] += delta.name or ""
            call["arguments"] += delta.arguments or ""
    content += parser.flush() or ""
    return content, calls, deltas


def by_char(text: str) -> list[str]:
    return list(text)


# ----- parse_complete -------------------------------------------------------


def test_single_tool_call_parsing() -> None:
    result = ErgoToolParser().parse_complete(
        frame("get_weather", {"city": "Paris"})
    )
    assert result.content is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"city":"Paris"}'


def test_multiple_tool_calls_parsing() -> None:
    response = frame("get_weather", {"city": "Paris"}) + frame(
        "get_time", {"zone": "CET"}
    )
    result = ErgoToolParser().parse_complete(response)
    assert [c.name for c in result.tool_calls] == ["get_weather", "get_time"]
    assert [c.arguments for c in result.tool_calls] == [
        '{"city":"Paris"}',
        '{"zone":"CET"}',
    ]


def test_response_without_tool_calls() -> None:
    result = ErgoToolParser().parse_complete("The answer is 4.")
    assert result.content == "The answer is 4."
    assert result.tool_calls == []


def test_empty_response() -> None:
    result = ErgoToolParser().parse_complete("")
    assert result.content == ""
    assert result.tool_calls == []


def test_content_before_tool_calls() -> None:
    result = ErgoToolParser().parse_complete(
        "Let me look.\n" + frame("search", {"q": "x"})
    )
    assert result.content == "Let me look."
    assert result.tool_calls[0].name == "search"


def test_name_after_arguments() -> None:
    response = BEGIN + '{"arguments":{"q":"x"},"name":"search"}' + END
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert (call.name, call.arguments) == ("search", '{"q":"x"}')


def test_name_inside_arguments_is_not_the_tool_name() -> None:
    response = BEGIN + '{"name":"f","arguments":{"name":"g"}}' + END
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert (call.name, call.arguments) == ("f", '{"name":"g"}')


def test_unicode_name() -> None:
    call = (
        ErgoToolParser()
        .parse_complete(BEGIN + '{"name":"wetter_für","arguments":{}}' + END)
        .tool_calls[0]
    )
    assert call.name == "wetter_für"


def test_complex_parameters() -> None:
    arguments = {
        "nested": {"list": [1, 2.5, {"deep": True}], "none": None},
        "flag": False,
        "text": "a}b{c",
    }
    call = (
        ErgoToolParser()
        .parse_complete(frame("process", arguments))
        .tool_calls[0]
    )
    assert json.loads(call.arguments) == arguments


def test_arguments_keep_the_model_bytes() -> None:
    response = BEGIN + '{"name":"f","arguments":{"b": 1,  "a":2}}' + END
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert call.arguments == '{"b": 1,  "a":2}'


def test_arguments_written_as_a_json_string() -> None:
    response = BEGIN + '{"name":"f","arguments":"{\\"a\\":1}"}' + END
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert call.arguments == '{"a":1}'


def test_empty_parameters() -> None:
    call = ErgoToolParser().parse_complete(frame("ping", {})).tool_calls[0]
    assert call.arguments == "{}"


def test_a_call_without_its_close_is_parsed() -> None:
    response = BEGIN + '{"name":"f","arguments":{"a":1}}'
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert (call.name, call.arguments) == ("f", '{"a":1}')


def test_an_empty_frame_raises_error() -> None:
    with pytest.raises(ValueError, match="no valid tool calls"):
        ErgoToolParser().parse_complete(BEGIN + END)


def test_a_cut_call_is_no_call() -> None:
    with pytest.raises(ValueError, match="no valid tool calls"):
        ErgoToolParser().parse_complete(BEGIN + '{"name":"f","arguments":{"a')


def test_an_abandoned_frame_does_not_swallow_the_next_call() -> None:
    response = BEGIN + '{"name":"f","arguments":{"a' + frame("g", {"b": 2})
    calls = ErgoToolParser().parse_complete(response).tool_calls
    assert [(c.name, c.arguments) for c in calls] == [("g", '{"b":2}')]


def test_unique_tool_call_ids() -> None:
    ids = {
        ErgoToolParser().parse_complete(frame("f", {})).tool_calls[0].id
        for _ in range(10)
    }
    assert len(ids) == 10


def test_tool_call_id_format() -> None:
    call = ErgoToolParser().parse_complete(frame("f", {})).tool_calls[0]
    assert call.id.startswith("call_")


def test_response_structure() -> None:
    result = ErgoToolParser().parse_complete(frame("f", {"a": 1}))
    assert isinstance(result, ParsedToolResponse)
    assert all(isinstance(c, ParsedToolCall) for c in result.tool_calls)


def test_whitespace_handling() -> None:
    response = BEGIN + '{ "name" : "f" , "arguments" : {"a": 1} }' + END
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert (call.name, call.arguments) == ("f", '{"a": 1}')


def test_special_characters_in_arguments() -> None:
    arguments = {
        "quote": 'say "hi"',
        "regex": r"^\d+\s*$",
        "unicode": "日本語 🙂",
        "newline": "a\nb",
        "marker": "<ctrl2>",
    }
    response = (
        BEGIN
        + json.dumps(
            {"name": "f", "arguments": arguments},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + END
    )
    call = ErgoToolParser().parse_complete(response).tool_calls[0]
    assert json.loads(call.arguments) == arguments


def test_multiple_tool_calls_same_function() -> None:
    response = frame("f", {"a": 1}) + frame("f", {"a": 2})
    calls = ErgoToolParser().parse_complete(response).tool_calls
    assert [c.arguments for c in calls] == ['{"a":1}', '{"a":2}']
    assert calls[0].id != calls[1].id


def test_text_after_a_call_is_dropped() -> None:
    # Pins the gap the TODO on ErgoToolParser names: vLLM and the format
    # spec keep this text as content.
    response = frame("f", {}) + "Done."
    result = ErgoToolParser().parse_complete(response)
    assert result.content is None
    assert len(result.tool_calls) == 1
    for chunks in (by_char(response), [frame("f", {}), "Done."]):
        content, calls, deltas = stream(chunks)
        assert content == ""
        assert not any(d.content for d in deltas)
        assert list(calls) == [0]


# ----- parse_delta ----------------------------------------------------------


def test_reset_clears_buffer() -> None:
    parser = ErgoToolParser()
    parser.parse_delta(BEGIN + '{"name":"f"')
    parser.reset()
    assert parser._buffer == ""
    assert parser._state.tool_calls == []


def test_parse_delta_accumulates() -> None:
    parser = ErgoToolParser()
    parser.parse_delta("Hello ")
    parser.parse_delta(BEGIN)
    assert parser._buffer == "Hello " + BEGIN


def test_parse_delta_single_tool_call_streaming() -> None:
    fixed = uuid.UUID("12345678-1234-5678-9abc-def012345678")
    with patch("max.pipelines.lib.tool_parsing.uuid.uuid4", return_value=fixed):
        expected_id = generate_call_id()
        _, _, deltas = stream(
            [BEGIN, '{"name":"get_weather",', '"arguments":{"ci']
            + ['ty":"Paris"}', "}", END]
        )
    assert deltas == [
        ParsedToolCallDelta(index=0, id=expected_id, name="get_weather"),
        ParsedToolCallDelta(index=0, arguments='{"ci'),
        ParsedToolCallDelta(index=0, arguments='ty":"Paris"}'),
    ]


def test_parse_delta_multiple_tool_calls_streaming() -> None:
    response = frame("f", {"a": 1}) + frame("g", {"b": [1, 2]})
    content, calls, _ = stream(by_char(response))
    assert content == ""
    assert [(c["name"], c["arguments"]) for c in calls.values()] == [
        ("f", '{"a":1}'),
        ("g", '{"b":[1,2]}'),
    ]


def test_parse_delta_with_content_before_tools() -> None:
    content, calls, _ = stream(by_char("Checking." + frame("f", {"a": 1})))
    assert content == "Checking."
    assert calls[0]["arguments"] == '{"a":1}'


def test_parse_delta_argument_diffing() -> None:
    _, _, deltas = stream(
        [BEGIN, '{"name":"f","arguments":{"a":', '"xy', 'z"}}', END]
    )
    args = [d.arguments for d in deltas if d.arguments]
    assert args == ['{"a":', '"xy', 'z"}']


def test_parse_delta_reset_clears_state() -> None:
    parser = ErgoToolParser()
    stream(by_char(frame("f", {"a": 1})), parser)
    parser.reset()
    _, calls, _ = stream(by_char(frame("g", {})), parser)
    assert list(calls) == [0]
    assert calls[0]["name"] == "g"


def test_parse_delta_partial_marker_handling() -> None:
    parser = ErgoToolParser()
    result = parser.parse_delta("Hi <ctr")
    assert result is not None
    assert result[0].content == "Hi "
    assert parser.parse_delta("l3>") == []


def test_parse_delta_partial_marker_that_is_text() -> None:
    content, calls, _ = stream(["a <ctr", "l and more"])
    assert content == "a <ctrl and more"
    assert calls == {}


def test_parse_delta_mid_token_splits() -> None:
    _, calls, _ = stream(
        ["<ct", "rl3>{", '"na', 'me":"f","argu', 'ments":{}}<ct', "rl4>"]
    )
    assert (calls[0]["name"], calls[0]["arguments"]) == ("f", "{}")


def test_parse_delta_calls_separated_by_text() -> None:
    response = frame("f", {}) + "\n" + frame("g", {"x": 1})
    _, calls, _ = stream(by_char(response))
    assert [c["name"] for c in calls.values()] == ["f", "g"]


def test_parse_delta_no_tool_calls() -> None:
    content, calls, deltas = stream(["The ", "answer ", "is 4."])
    assert content == "The answer is 4."
    assert calls == {}
    assert not any(d.name or d.arguments for d in deltas)


def test_parse_complete_whitespace_only_before_tool_calls() -> None:
    result = ErgoToolParser().parse_complete("  \n" + frame("f", {}))
    assert result.content is None


def test_parse_delta_empty_arguments() -> None:
    _, calls, deltas = stream([BEGIN, '{"name":"f","arguments":{}}', END])
    assert calls[0]["arguments"] == "{}"
    assert [d.arguments for d in deltas if d.arguments] == ["{}"]


def test_parse_delta_withholds_a_name_written_after_the_arguments() -> None:
    chunks = [BEGIN, '{"arguments":{"q":"x"}', ',"name":"s"}', END]
    _, calls, _ = stream(chunks)
    assert (calls[0]["name"], calls[0]["arguments"]) == ("s", '{"q":"x"}')


def test_parse_delta_reads_a_name_written_last_once_its_object_closes() -> None:
    parser = ErgoToolParser()
    parser.parse_delta(BEGIN)
    assert parser.parse_delta('{"arguments":{"q":"x"},"name":"s"') == []
    opened = parser.parse_delta("}")
    assert opened is not None
    assert [(d.name, d.arguments) for d in opened] == [
        ("s", None),
        (None, '{"q":"x"}'),
    ]
    assert parser.parse_delta(END) == []


def test_parse_delta_sends_no_name_from_an_open_object() -> None:
    # The arguments hold what could pass for the frame's name and its end.
    body = '{"arguments":{"name":"no","t":"}","n":{"name":"no"}},"name":"s"}'
    for cut in range(len(body)):
        _, calls, _ = stream(by_char(BEGIN + body[:cut]))
        assert calls == {}, body[:cut]
    _, calls, _ = stream(by_char(BEGIN + body))
    assert (calls[0]["name"], calls[0]["arguments"]) == (
        "s",
        '{"name":"no","t":"}","n":{"name":"no"}}',
    )


def test_parse_delta_string_arguments_arrive_decoded() -> None:
    chunks = [BEGIN, '{"name":"f","arguments":"{\\"a', '\\":1}"}', END]
    _, calls, _ = stream(chunks)
    assert calls[0]["arguments"] == '{"a":1}'


@pytest.mark.parametrize(
    "response",
    [
        frame("get_weather", {"city": "Paris", "units": ["c", "f"]}),
        "Before." + frame("a", {}) + frame("b", {"n": {"m": [1, None]}}),
        BEGIN + '{"name":"f","arguments":{"a": 1,  "b" :"}{"}}' + END,
        BEGIN + '{"arguments":{"q":"x"},"name":"s"}' + END,
        BEGIN + '{"name":"wetter_für","arguments":{"ort":"Zürich 🙂"}}' + END,
        BEGIN + '{"name":"f","arguments":{"a":1}}',
        BEGIN + '{"arguments":{"q":"x"},"name":"search"}',
        BEGIN + '{"arguments":{"q":"x"},"name":"s"}' + frame("g", {"b": 2}),
        BEGIN + '{"arguments":{"q":"x"},"name":"s"} and no close',
        BEGIN + '{"arguments":{"q":"x"},"name":"s"} and a close' + END,
        BEGIN + '{"arguments":"{\\"a\\":1}","name":"f"}',
    ],
)
def test_streaming_and_non_streaming_agree(response: str) -> None:
    complete = ErgoToolParser().parse_complete(response)
    parsed = [(c.name, c.arguments) for c in complete.tool_calls]
    for chunks in (by_char(response), [response]):
        content, calls, _ = stream(chunks)
        assert (content.strip() or None) == complete.content
        assert [(c["name"], c["arguments"]) for c in calls.values()] == parsed


def test_an_abandoned_frame_streams_as_a_malformed_call() -> None:
    # parse_complete drops the cut frame, but the stream has sent its start
    # by then and cannot take it back.
    response = BEGIN + '{"name":"f","arguments":{"a' + frame("g", {"b": 2})
    _, calls, _ = stream(by_char(response))
    assert [(c["name"], c["arguments"]) for c in calls.values()] == [
        ("f", '{"a'),
        ("g", '{"b":2}'),
    ]


# ----- grammar --------------------------------------------------------------

_MARKERS = ["<ctrl0>", "<ctrl1>", "<ctrl2>", BEGIN, END]
_STOPS = ["<ctrl100>", "<eos>"]


def _tool(
    name: str, parameters: dict[str, Any], strict: bool = True
) -> dict[str, Any]:
    # A served request reaches the grammar with ``strict`` resolved to a
    # bool by the tool-call policy, so these tools always set it.
    return {
        "type": "function",
        "function": {"name": name, "parameters": parameters, "strict": strict},
    }


_WEATHER_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_WEATHER = _tool("get_weather", _WEATHER_SCHEMA)


def _tokenizer_over(ids: dict[str, int]) -> ErgoTokenizer:
    """Returns an Ergo tokenizer whose markers have ``ids``.

    As in the checkpoint, the markers are special through their added-token
    flag alone, so ``all_special_ids`` leaves them out.
    """
    vocab = {chr(i): i for i in range(256)} | ids
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token=chr(0)))
    backend.add_special_tokens([AddedToken(m, special=True) for m in ids])
    tokenizer = ErgoTokenizer.__new__(ErgoTokenizer)
    tokenizer.delegate = PreTrainedTokenizerFast(tokenizer_object=backend)
    return tokenizer


class _Grammar:
    """A compiled Ergo grammar over bytes plus one token per marker.

    With no tools and a ``schema``, it is the plain JSON-schema grammar that
    serving builds for a ``response_format`` alone.
    """

    def __init__(
        self,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, object],
        with_tokenizer: bool = False,
        schema: dict[str, Any] | None = None,
    ) -> None:
        vocab = [bytes([i]) for i in range(256)]
        self.ids: dict[str, int] = {}
        for marker in _MARKERS + _STOPS:
            self.ids[marker] = len(vocab)
            vocab.append(marker.encode())
        self.size = len(vocab)
        info = xgr.TokenizerInfo(
            vocab,
            vocab_type=xgr.VocabType.RAW,
            stop_token_ids=[self.ids[s] for s in _STOPS],
            special_token_ids=[self.ids[m] for m in _MARKERS + _STOPS],
        )
        compiler = xgr.GrammarCompiler(info)
        if schema is not None and not tools:
            compiled = compiler.compile_json_schema(json.dumps(schema))
        else:
            compiled = compiler.compile_structural_tag(
                ErgoToolParser.generate_tool_call_grammar(
                    tools=tools,
                    tokenizer=(
                        _tokenizer_over(self.ids) if with_tokenizer else None
                    ),
                    tool_choice=tool_choice,
                )
            )
        self.matcher = xgr.GrammarMatcher(compiled)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        while text:
            marker = next((m for m in self.ids if text.startswith(m)), None)
            if marker is not None:
                ids.append(self.ids[marker])
                text = text[len(marker) :]
            else:
                ids.extend(text[0].encode())
                text = text[1:]
        return ids

    def decode(self, ids: list[int]) -> str:
        texts = {i: m for m, i in self.ids.items()}
        out = b""
        for i in ids:
            out += texts[i].encode() if i in texts else bytes([i])
        return out.decode()

    def accepts(self, text: str) -> bool:
        return all(self.matcher.accept_token(t) for t in self.encode(text))

    def allowed(self) -> set[int]:
        bitmask = np.full((xgr.get_bitmask_size(self.size),), -1, np.int32)
        self.matcher.fill_next_token_bitmask(bitmask)
        return {
            t
            for t in range(self.size)
            if (int(bitmask[t >> 5]) >> (t & 31)) & 1
        }


def test_grammar_accepts_a_call_as_the_template_writes_it() -> None:
    grammar = _Grammar([_WEATHER], "auto")
    assert grammar.accepts(frame("get_weather", {"city": "Paris"}))
    assert grammar.ids["<ctrl100>"] in grammar.allowed()


def test_grammar_rejects_an_undeclared_tool() -> None:
    grammar = _Grammar([_WEATHER], "auto")
    assert not grammar.accepts(frame("get_time", {}))


def test_grammar_types_the_arguments() -> None:
    assert not _Grammar([_WEATHER], "auto").accepts(
        frame("get_weather", {"city": 3})
    )
    assert not _Grammar([_WEATHER], "auto").accepts(
        BEGIN + '{"name":"get_weather","arguments":{"city": "Paris"}}'
    )


def test_grammar_leaves_a_non_strict_tool_untyped() -> None:
    loose = _tool("get_weather", _WEATHER_SCHEMA, strict=False)
    assert _Grammar([loose], "auto").accepts(
        frame("get_weather", {"city": 3, "extra": [1]})
    )


def test_grammar_auto_allows_more_calls_and_no_reasoning_markers() -> None:
    grammar = _Grammar([_WEATHER], "auto")
    assert grammar.accepts(frame("get_weather", {"city": "a"}) + "\n")
    allowed = grammar.allowed()
    assert grammar.ids[BEGIN] in allowed
    assert grammar.ids["<ctrl1>"] not in allowed
    assert grammar.ids["<ctrl2>"] not in allowed


def test_grammar_excludes_the_markers_the_tokenizer_flags_special() -> None:
    grammar = _Grammar([_WEATHER], "auto", with_tokenizer=True)
    assert grammar.accepts(frame("get_weather", {"city": "a"}))
    allowed = grammar.allowed()
    assert {grammar.ids[t] for t in (BEGIN, *_STOPS)} <= allowed
    assert not {grammar.ids[t] for t in _MARKERS if t != BEGIN} & allowed


def test_grammar_required_starts_with_a_call() -> None:
    grammar = _Grammar([_WEATHER], "required")
    assert grammar.allowed() == {grammar.ids[BEGIN]}
    assert grammar.accepts(frame("get_weather", {"city": "a"}) * 2)


def test_grammar_named_choice_allows_one_call() -> None:
    grammar = _Grammar(
        [_WEATHER, _tool("get_time", {"type": "object"})],
        {"type": "function", "function": {"name": "get_time"}},
    )
    assert grammar.accepts(frame("get_time", {}))
    assert grammar.ids[BEGIN] not in grammar.allowed()


def test_grammar_needs_xgrammar() -> None:
    with pytest.raises(InputError, match="xgrammar"):
        ErgoToolParser.generate_tool_call_grammar(
            tools=[_WEATHER], backend="llguidance"
        )


# ----- grammar and reasoning parser ------------------------------------------

_THINKING = "User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>"
_PARIS = frame("get_weather", {"city": "Paris"})
_GET_WEATHER = {"type": "function", "function": {"name": "get_weather"}}


def _serve(
    prompt: str,
    output: str,
    tool_choice: str | dict[str, object] | None = None,
    schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Samples ``output`` under the grammar as the Python engine enforces it.

    Builds the enforcement state as serving does. The thinking-region setup
    is a copy of ``_ThinkingRegionNewContext`` in
    ``max.pipelines.lib.registry``, which needs a tokenizer and a context to
    call, so a change to that wiring does not fail these tests; a change to
    ``GrammarEnforcementState`` does.

    A ``tool_choice`` gives a tool grammar, whose tool region opens at the
    tool parser's call marker; a ``schema`` alone gives the plain JSON-schema
    grammar, with no tool region; with neither there is no grammar. A prompt
    that leaves reasoning open starts in the thinking region. Checks that the
    mask allows each enforced token and that the reasoning parser reads every
    token the matcher consumes as content.

    Returns:
        The reasoning and the content, as the reasoning parser splits them.
    """
    assert tool_choice is None or schema is None
    tools = [_WEATHER] if tool_choice is not None else []
    grammar = _Grammar(tools, tool_choice or "auto", schema=schema)
    ids = grammar.ids
    has_grammar = tool_choice is not None or schema is not None
    forced = tool_choice not in (None, "auto")
    state = GrammarEnforcementState(
        grammar_enforced=forced or schema is not None,
        tools_forced=forced,
        has_json_schema=schema is not None,
    )
    if tool_choice is not None:
        start, end = StructuredOutputHelper._get_tool_region_tags("ergo")
        assert start is not None
        state.tool_region = StructuredOutputRegionDelimiters(
            start_token_ids=[ids[start]],
            end_token_ids=[ids[end]] if end is not None else None,
        )
    parser = ErgoReasoningParser(
        ids["<ctrl1>"],
        ids["<ctrl2>"],
        (ids[BEGIN], ids[END]),
        [ids[s] for s in _STOPS],
    )
    reasoning = parser.may_reason_after_prompt(grammar.encode(prompt))
    if reasoning and has_grammar:
        state.thinking_region_delimiters = StructuredOutputRegionDelimiters(
            end_token_ids=[ids["<ctrl2>"]]
        )
        state._in_thinking_region = True
        state.grammar_enforced = False
    stops = {ids[s] for s in _STOPS}
    reasoning_ids: list[int] = []
    content_ids: list[int] = []
    for token in grammar.encode(output):
        if has_grammar and state.grammar_enforced:
            assert token in grammar.allowed(), grammar.decode([token])
        parsed = parser.stream([token], reasoning)
        reasoning = parsed.is_still_reasoning
        reasoning_ids += parsed.span.extract_reasoning([token])
        content_ids += parsed.span.extract_content([token])
        if not has_grammar:
            continue
        if token in stops:
            state.grammar_enforced = False
        elif state.update_enforcement_state(token):
            assert content_ids[-1:] == [token], grammar.decode([token])
            assert grammar.matcher.accept_token(token)
    return grammar.decode(reasoning_ids), grammar.decode(content_ids)


@pytest.mark.parametrize("tool_choice", ["auto", "required", _GET_WEATHER])
@pytest.mark.parametrize(
    ("prompt", "output", "reasoning"),
    [
        (_THINKING, "Plan.<ctrl2>" + _PARIS, "Plan."),
        (_THINKING, "Need the weather." + _PARIS, "Need the weather."),
        (_THINKING + "<ctrl2>", _PARIS, ""),
    ],
)
def test_the_grammar_and_the_reasoning_parser_end_reasoning_together(
    tool_choice: str | dict[str, object],
    prompt: str,
    output: str,
    reasoning: str,
) -> None:
    got, content = _serve(prompt, output + "<ctrl100>", tool_choice)
    assert got == reasoning
    calls = ErgoToolParser().parse_complete(content).tool_calls
    assert [(c.name, c.arguments) for c in calls] == [
        ("get_weather", '{"city":"Paris"}')
    ]


# llm_fuzz's resumed_turn_response_format: a call in the history, a
# response_format, and no tools.
_DURATION_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "integer"},
        "unit": {"type": "string", "enum": ["seconds", "minutes"]},
    },
    "required": ["answer", "unit"],
    "additionalProperties": False,
}
_RECORD = frame("record_duration", {"answer": 235, "unit": "seconds"})
_RESUMED = (
    "User<ctrl0>How long did stage one take?<ctrl100>\nAssistant<ctrl0>"
    "<ctrl1><ctrl2>" + frame("record_duration", {"answer": 95}) + "<ctrl100>"
    "\nCodeExecutor<ctrl0>recorded<ctrl100>\nUser<ctrl0>And in total?"
    "<ctrl100>\nAssistant<ctrl0><ctrl1>"
)
_DOCUMENT = '{"answer":235,"unit":"seconds"}'


@pytest.mark.parametrize(
    ("prompt", "schema", "answer"),
    [
        (_RESUMED, _DURATION_SCHEMA, _DOCUMENT),
        (_THINKING, _DURATION_SCHEMA, _DOCUMENT),
        (_THINKING, None, "It took 235 s."),
    ],
)
def test_without_a_tool_region_a_call_in_reasoning_reaches_content(
    prompt: str, schema: dict[str, Any] | None, answer: str
) -> None:
    # Pins a gap. With a response_format alone, or with no grammar, the
    # grammar stays in the thinking region until <ctrl2>, but the parser,
    # which cannot see that the request has no tool region, ends reasoning
    # at <ctrl3>. The frame and the reasoning after it reach content ahead
    # of the answer. A fix (the TODO in ``reasoning.py``) makes this fail.
    output = "Need a check." + _RECORD + "Total is 235 s.<ctrl2>" + answer
    got, content = _serve(prompt, output + "<ctrl100>", schema=schema)
    assert got == "Need a check."
    assert content == _RECORD + "Total is 235 s." + answer + "<ctrl100>"
