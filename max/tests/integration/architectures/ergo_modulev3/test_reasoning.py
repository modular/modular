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
"""Ergo's reasoning parser, over a stand-in vocabulary.

Each marker is one token with the checkpoint's id; other text is one token
per character.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock

import pytest
from max.pipelines.architectures.ergo_modulev3.reasoning import (
    ErgoReasoningParser,
)

_IDS = {
    "<eos>": 1,
    "<ctrl1>": 8,
    "<ctrl2>": 9,
    "<ctrl3>": 10,
    "<ctrl4>": 11,
    "<ctrl100>": 248,
}
_TEXTS = {i: t for t, i in _IDS.items()}
_SPLIT = re.compile("|".join(re.escape(m) for m in _IDS) + "|.", re.DOTALL)
_CHAR = 1000

# The generation prompts with thinking on and off.
THINKING = "User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>"
NO_THINKING = THINKING + "<ctrl2>"
HISTORY = (
    "User<ctrl0>a<ctrl100>\nAssistant<ctrl0><ctrl1>r<ctrl2>b<ctrl100>\n"
    + THINKING
)
CALL = '<ctrl3>{"name":"f","arguments":{"a":1}}<ctrl4>'


def encode(text: str) -> list[int]:
    return [
        _IDS[piece] if piece in _IDS else _CHAR + ord(piece)
        for piece in _SPLIT.findall(text)
    ]


def decode(ids: Sequence[int]) -> str:
    return "".join(_TEXTS.get(i) or chr(i - _CHAR) for i in ids)


def parser() -> ErgoReasoningParser:
    return ErgoReasoningParser(8, 9, (10, 11), (248, 1))


def split(prompt: str, output: str, chunk: int = 1) -> tuple[str, str]:
    """Returns the reasoning and the content of ``output``, streamed."""
    p = parser()
    reasoning = p.will_reason_after_prompt(encode(prompt))
    ids = encode(output)
    reasoning_ids: list[int] = []
    content_ids: list[int] = []
    for at in range(0, len(ids), chunk):
        delta = ids[at : at + chunk]
        parsed = p.stream(delta, reasoning)
        reasoning = parsed.is_still_reasoning
        reasoning_ids += parsed.span.extract_reasoning(delta)
        content_ids += parsed.span.extract_content(delta)
    return decode(reasoning_ids), decode(content_ids)


def test_the_generation_prompt_opens_reasoning() -> None:
    assert parser().will_reason_after_prompt(encode(THINKING))


def test_enable_thinking_false_closes_it() -> None:
    assert not parser().will_reason_after_prompt(encode(NO_THINKING))


def test_a_closed_block_in_the_history_does_not_close_the_new_turn() -> None:
    assert parser().will_reason_after_prompt(encode(HISTORY))


@pytest.mark.parametrize(
    "prompt", ["plain text", "User<ctrl0>hi<ctrl100>", "x<ctrl1>y<eos>"]
)
def test_a_prompt_without_an_open_block_is_answered_as_content(
    prompt: str,
) -> None:
    assert not parser().will_reason_after_prompt(encode(prompt))


def test_a_call_opener_in_the_prompt_tail_ends_reasoning() -> None:
    assert not parser().will_reason_after_prompt(encode(THINKING + CALL))


@pytest.mark.parametrize("chunk", [1, 3, 1000])
def test_reasoning_then_content(chunk: int) -> None:
    assert split(THINKING, "think<ctrl2>answer", chunk) == ("think", "answer")


@pytest.mark.parametrize("chunk", [1, 4, 1000])
def test_reasoning_then_one_call(chunk: int) -> None:
    assert split(THINKING, "plan<ctrl2>" + CALL, chunk) == ("plan", CALL)


def test_parallel_calls_reach_the_content_in_order() -> None:
    second = CALL.replace('"f"', '"g"')
    assert split(THINKING, "p<ctrl2>" + CALL + second) == ("p", CALL + second)


def test_thinking_off_reads_the_whole_reply_as_content() -> None:
    assert split(NO_THINKING, "answer" + CALL) == ("", "answer" + CALL)


def test_a_reply_cut_inside_reasoning_is_reasoning() -> None:
    assert split(THINKING, "still thinking") == ("still thinking", "")


@pytest.mark.parametrize("chunk", [1, 4, 1000])
def test_a_call_opener_ends_reasoning(chunk: int) -> None:
    # The close the model writes after the call closes nothing, so it is
    # dropped.
    reasoning, content = split(THINKING, "r" + CALL + "s<ctrl2>done", chunk)
    assert reasoning == "r"
    assert content == CALL + "sdone"


def test_stray_closes_are_dropped() -> None:
    assert split(THINKING, "r<ctrl2>a<ctrl2>b<ctrl4>c") == ("r", "abc")


def test_a_repeated_open_is_dropped() -> None:
    assert split(THINKING, "a<ctrl1>b<ctrl2>c") == ("ab", "c")


def test_an_open_in_the_content_starts_a_second_block() -> None:
    assert split(THINKING, "r<ctrl2>a<ctrl1>s<ctrl2>b") == ("rs", "ab")


def test_reasoning_inside_a_call_leaves_the_call_whole() -> None:
    output = '<ctrl2><ctrl3>{"name":"f",<ctrl1>hm<ctrl2>"arguments":{}}<ctrl4>'
    assert split(THINKING, output) == (
        "hm",
        '<ctrl3>{"name":"f","arguments":{}}<ctrl4>',
    )


def test_the_end_of_turn_token_follows_its_channel() -> None:
    assert split(THINKING, "r<ctrl2>a<ctrl100>") == ("r", "a<ctrl100>")


def test_a_reply_that_starts_outside_reasoning_is_content() -> None:
    p = parser()
    ids = encode("answer")
    parsed = p.stream(ids, is_currently_reasoning=False)
    assert not parsed.is_still_reasoning
    assert decode(parsed.span.extract_content(ids)) == "answer"


def test_reset_forgets_an_open_call() -> None:
    p = parser()
    p.stream(encode("<ctrl3>{"), is_currently_reasoning=False)
    p.reset()
    ids = encode("<ctrl4>x")
    parsed = p.stream(ids, is_currently_reasoning=False)
    assert decode(parsed.span.extract_content(ids)) == "x"


def test_from_tokenizer_resolves_the_marker_ids() -> None:
    tokenizer = MagicMock()
    tokenizer.encode = AsyncMock(
        side_effect=lambda text, add_special_tokens: [_IDS[text]]
    )
    built = asyncio.run(ErgoReasoningParser.from_tokenizer(tokenizer))
    ids = encode("r<ctrl2>a")
    parsed = built.stream(ids)
    assert decode(parsed.span.extract_content(ids)) == "a"
    assert (
        asyncio.run(ErgoReasoningParser.reasoning_end_token_id(tokenizer)) == 9
    )


def test_from_tokenizer_names_a_missing_marker() -> None:
    tokenizer = MagicMock()
    tokenizer.encode = AsyncMock(return_value=[5, 6])
    with pytest.raises(ValueError, match="<ctrl1>"):
        asyncio.run(ErgoReasoningParser.from_tokenizer(tokenizer))
