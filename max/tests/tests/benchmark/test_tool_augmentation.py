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

"""Tests for dataset-agnostic tool-definition mixing."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from max.benchmark.benchmark_serving import parse_args
from max.benchmark.benchmark_shared.config import ServingBenchmarkConfig
from max.benchmark.benchmark_shared.datasets.chat_judge import (
    ChatJudgeChatSamples,
)
from max.benchmark.benchmark_shared.datasets.tool_augmentation import (
    augment_samples_with_tools,
)
from max.benchmark.benchmark_shared.datasets.types import (
    ChatMessage,
    ChatSamples,
    ChatSession,
    RequestSamples,
    SampledRequest,
    SessionMessage,
    TextContentBlock,
)
from max.benchmark.benchmark_shared.seeds import Seeds
from tests.benchmark.benchmark_fakes import make_sampled_request

_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "read_file"}},
    {"type": "function", "function": {"name": "run_shell"}},
]
# Words the fake template spends on each tool, so the block for _TOOLS costs 8.
_WORDS_PER_TOOL = 4


def _word_tokenizer(
    *, template_renders_tools: bool = True, model_max_length: int = 100_000
) -> MagicMock:
    """A tokenizer whose tokens are words, each carrying its leading spaces.

    Its chat template renders each tool as ``_WORDS_PER_TOOL`` words, so the
    carve-out the augmentation computes is known exactly.

    Holding the leading spaces, as a real BPE's tokens do, makes decoding a
    lossless inverse of encoding for text that does not end in whitespace; a
    trailing whitespace run belongs to no token and is dropped. Splitting on
    whitespace alone would drop the opening space of a window, so a window
    that started on one would decode to text a character short of what it
    encoded.
    """
    vocab: dict[str, int] = {}
    words: list[str] = []

    def encode(text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in re.findall(r"\s*\S+", text):
            if word not in vocab:
                vocab[word] = len(words)
                words.append(word)
            ids.append(vocab[word])
        return ids

    def decode(ids: list[int]) -> str:
        return "".join(words[i] for i in ids)

    def apply_chat_template(
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> str:
        rendered = ["<sys>"]
        if tools and template_renders_tools:
            rendered += ["tool"] * (_WORDS_PER_TOOL * len(tools))
        rendered += [m["content"] for m in messages]
        return " ".join(rendered)

    tokenizer = MagicMock()
    tokenizer.encode.side_effect = encode
    tokenizer.decode.side_effect = decode
    tokenizer.apply_chat_template.side_effect = apply_chat_template
    tokenizer.model_max_length = model_max_length
    return tokenizer


def _first_turn_text(num_words: int, word_len: int = 0) -> str:
    """``w<i>`` words, right-padded with ``x`` to ``word_len`` when given."""
    if not word_len:
        return " ".join(f"w{i}" for i in range(num_words))
    return " ".join(f"w{i}".ljust(word_len, "x") for i in range(num_words))


def _make_session(session_id: int, num_user_turns: int = 3) -> ChatSession:
    messages: list[SessionMessage] = []
    for i in range(num_user_turns):
        messages.append(
            SessionMessage(
                source="user",
                content=_first_turn_text(20) if i == 0 else f"turn {i}",
                num_tokens=20 if i == 0 else 2,
            )
        )
        messages.append(
            SessionMessage(source="assistant", content="", num_tokens=5)
        )
    return ChatSession(id=session_id, messages=messages)


def _make_request(prompt: str = "hi") -> SampledRequest:
    return make_sampled_request(prompt, prompt_len=len(prompt.split()))


def _user_turns(session: ChatSession) -> list[SessionMessage]:
    return [m for m in session.messages if m.source == "user"]


def test_zero_fraction_is_noop() -> None:
    sessions = [_make_session(i) for i in range(5)]
    augment_samples_with_tools(
        ChatSamples(chat_sessions=sessions),
        tools=_TOOLS,
        fraction=0.0,
        tokenizer=_word_tokenizer(),
        seeds=Seeds(0),
    )
    assert all(m.tools is None for s in sessions for m in s.messages)
    assert _user_turns(sessions[0])[0].content == _first_turn_text(20)


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_rejects_out_of_range_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="must be in"):
        augment_samples_with_tools(
            RequestSamples(requests=[_make_request()]),
            tools=_TOOLS,
            fraction=fraction,
            tokenizer=None,
            seeds=Seeds(0),
        )


def test_rejects_empty_tools() -> None:
    with pytest.raises(ValueError, match="at least one"):
        augment_samples_with_tools(
            RequestSamples(requests=[_make_request()]),
            tools=[],
            fraction=1.0,
            tokenizer=None,
            seeds=Seeds(0),
        )


def test_selection_is_per_session_and_covers_every_turn() -> None:
    """A selected session carries tools on every user turn, so no session
    toggles them mid-conversation and misses the prefix cache for it."""
    sessions = [_make_session(i, num_user_turns=4) for i in range(1000)]
    augment_samples_with_tools(
        ChatSamples(chat_sessions=sessions),
        tools=_TOOLS,
        fraction=0.68,
        tokenizer=None,
        seeds=Seeds(0),
    )
    selected = 0
    for session in sessions:
        offered = [m.tools is not None for m in _user_turns(session)]
        assert all(offered) or not any(offered)
        selected += all(offered)
        assert all(
            m.tools is None for m in session.messages if m.source != "user"
        )
    # Loose bound: a Bernoulli(0.68) draw over 1000 sessions essentially never
    # lands outside +/- 0.08 of the target.
    assert 600 < selected < 760


def test_block_is_carved_out_of_the_first_turn() -> None:
    """The rendered block replaces prompt tokens rather than adding to them:
    the first turn loses exactly the block's tokens off its tail, and its
    drawn ``num_tokens`` still describes the whole prompt."""
    session = _make_session(0)
    augment_samples_with_tools(
        ChatSamples(chat_sessions=[session]),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=_word_tokenizer(),
        seeds=Seeds(0),
    )
    first, *rest = _user_turns(session)
    block = _WORDS_PER_TOOL * len(_TOOLS)
    # Trimmed from the tail, so the shared system-prompt head survives.
    assert first.content == _first_turn_text(20 - block)
    assert first.num_tokens == 20
    assert [m.content for m in rest] == ["turn 1", "turn 2"]


@pytest.mark.parametrize(
    ("word_len", "window_encodes"),
    [
        pytest.param(0, (1, 2), id="short-words"),
        pytest.param(30, (3, 5), id="long-single-token-words"),
    ],
)
def test_long_first_turn_is_trimmed_from_a_window_at_its_end(
    word_len: int, window_encodes: tuple[int, int]
) -> None:
    """A long first turn loses the same tail tokens, but only a window at its
    end is encoded, so tool mixing does not encode every prompt whole.

    Long words pack more than the seed window's eight characters into a token,
    so the widening loop has to run before the window holds enough of them.

    Where the window's start lands follows from the character budget, so it can
    fall mid-word or on a space. The fake round-trips the turn exactly, as it
    does not end in whitespace, which is what lets the trimmed content be
    compared on its own terms.
    """
    num_words = 2_000
    first_turn = _first_turn_text(num_words, word_len)
    session = ChatSession(
        id=0,
        messages=[
            SessionMessage(
                source="user",
                content=first_turn,
                num_tokens=num_words,
            ),
            SessionMessage(source="assistant", content="", num_tokens=5),
        ],
    )
    tokenizer = _word_tokenizer()
    # Without an exact round trip this comparison would hold only while the
    # boundary happened to cut mid-word, where the raw head and the decoded
    # tail still meet without a lost space.
    round_trip = tokenizer.decode.side_effect(
        tokenizer.encode.side_effect(first_turn)
    )
    assert round_trip == first_turn
    augment_samples_with_tools(
        ChatSamples(chat_sessions=[session]),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=tokenizer,
        seeds=Seeds(0),
    )
    block = _WORDS_PER_TOOL * len(_TOOLS)
    assert session.messages[0].content == _first_turn_text(
        num_words - block, word_len
    )
    # Only the window's own encodes take a suffix of the turn; the other two
    # calls size the tool block from the template.
    windows = [
        call
        for call in tokenizer.encode.call_args_list
        if first_turn.endswith(call.args[0])
    ]
    assert window_encodes[0] <= len(windows) <= window_encodes[1]
    # The count alone cannot tell a window from the whole turn, which is also
    # one encode; the characters fed to the encoder do.
    assert sum(len(call.args[0]) for call in windows) < len(first_turn) // 4


def test_block_is_sized_from_json_when_the_template_ignores_tools() -> None:
    tokenizer = _word_tokenizer(template_renders_tools=False)
    session = _make_session(0)
    augment_samples_with_tools(
        ChatSamples(chat_sessions=[session]),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=tokenizer,
        seeds=Seeds(0),
    )
    json_tokens = len(json.dumps(_TOOLS).split())
    assert _user_turns(session)[0].content == _first_turn_text(20 - json_tokens)


def test_without_a_tokenizer_tools_attach_untrimmed() -> None:
    session = _make_session(0)
    augment_samples_with_tools(
        ChatSamples(chat_sessions=[session]),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=None,
        seeds=Seeds(0),
    )
    first = _user_turns(session)[0]
    assert first.tools == _TOOLS
    assert first.content == _first_turn_text(20)


def test_prompt_shorter_than_the_block_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    request = _make_request("too short")
    with caplog.at_level(logging.WARNING):
        augment_samples_with_tools(
            RequestSamples(requests=[request]),
            tools=_TOOLS,
            fraction=1.0,
            tokenizer=_word_tokenizer(),
            seeds=Seeds(0),
        )
    assert "shorter than" in caplog.text
    assert "max context" not in caplog.text
    assert request.tools == _TOOLS
    assert request.prompt_len == _WORDS_PER_TOOL * len(_TOOLS)


@pytest.mark.parametrize("chat", [False, True])
def test_grown_prompts_past_max_context_are_counted(
    caplog: pytest.LogCaptureFixture, chat: bool
) -> None:
    samples: RequestSamples | ChatSamples
    if chat:
        session = _make_session(0)
        _user_turns(session)[0].content = "too short"
        _user_turns(session)[0].num_tokens = 2
        samples = ChatSamples(chat_sessions=[session])
    else:
        samples = RequestSamples(requests=[_make_request("too short")])
    with caplog.at_level(logging.WARNING):
        augment_samples_with_tools(
            samples,
            tools=_TOOLS,
            fraction=1.0,
            # Grown to the 8-token block, either shape's total passes 20.
            tokenizer=_word_tokenizer(model_max_length=20),
            seeds=Seeds(0),
        )
    assert caplog.text.count("shorter than") == 1
    assert "1 of those" in caplog.text


def test_single_turn_requests_are_selected_and_trimmed() -> None:
    requests = [_make_request(_first_turn_text(20)) for _ in range(3)]
    augment_samples_with_tools(
        RequestSamples(requests=requests),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=_word_tokenizer(),
        seeds=Seeds(0),
    )
    block = _WORDS_PER_TOOL * len(_TOOLS)
    for request in requests:
        assert request.tools == _TOOLS
        assert request.prompt_formatted == _first_turn_text(20 - block)
        # Tools do not change how the drawn output length is honored.
        assert request.ignore_eos


def test_dataset_tools_are_kept_and_left_unselected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    own_tools: list[dict[str, Any]] = [
        {"type": "function", "function": {"name": "dataset_tool"}}
    ]
    request = _make_request(_first_turn_text(20))
    request.tools = own_tools
    with caplog.at_level(logging.WARNING):
        augment_samples_with_tools(
            RequestSamples(requests=[request]),
            tools=_TOOLS,
            fraction=1.0,
            tokenizer=_word_tokenizer(),
            seeds=Seeds(0),
        )
    assert request.tools == own_tools
    assert request.prompt_formatted == _first_turn_text(20)
    assert "already carry their dataset's tools" in caplog.text


def test_chat_message_prompts_are_sent_untrimmed_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages = [ChatMessage(role="user", content=[TextContentBlock(text="hi")])]
    request = make_sampled_request(messages)
    with caplog.at_level(logging.WARNING):
        augment_samples_with_tools(
            RequestSamples(requests=[request]),
            tools=_TOOLS,
            fraction=1.0,
            tokenizer=_word_tokenizer(),
            seeds=Seeds(0),
        )
    assert request.tools == _TOOLS
    assert request.prompt_formatted == messages
    assert "not trimmed" in caplog.text


def test_chat_judge_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Its driver builds its own requests and never reads the per-turn field,
    so attaching here would be reported but never sent."""
    session = _make_session(0)
    with caplog.at_level(logging.WARNING):
        augment_samples_with_tools(
            ChatJudgeChatSamples(chat_sessions=[session]),
            tools=_TOOLS,
            fraction=1.0,
            tokenizer=None,
            seeds=Seeds(0),
        )
    assert "chat-judge" in caplog.text
    assert all(m.tools is None for m in session.messages)


def test_seed_makes_selection_reproducible() -> None:
    def selected_with(seed: int) -> list[int | None]:
        sessions = [_make_session(i) for i in range(200)]
        augment_samples_with_tools(
            ChatSamples(chat_sessions=sessions),
            tools=_TOOLS,
            fraction=0.5,
            tokenizer=None,
            seeds=Seeds(seed),
        )
        return [s.id for s in sessions if _user_turns(s)[0].tools is not None]

    assert selected_with(7) == selected_with(7)
    assert selected_with(7) != selected_with(8)


def test_tools_flag_reads_inline_json_and_files(tmp_path: Path) -> None:
    """Every spelling goes through the CLI parser, which wraps the token."""
    tools_file = tmp_path / "tools.json"
    tools_file.write_text(json.dumps(_TOOLS))
    for value in (json.dumps(_TOOLS), str(tools_file)):
        args = parse_args(["--model", "m", "--tools", value])
        assert args.tools == _TOOLS


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("[]", "at least one tool definition"),
        ("[not json", "Failed to parse tools"),
        ('[{"type": "function"}]', "Invalid tools"),
        ("/nonexistent/tools.json", "not a readable file path"),
    ],
)
def test_tools_flag_rejects_malformed_input(value: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ServingBenchmarkConfig.model_validate({"model": "m", "tools": value})


@pytest.mark.parametrize("body_tokens", [2, 8, 20])
def test_short_chat_accounts_for_tool_block_minimum(body_tokens: int) -> None:
    session = _make_session(0)
    first = _user_turns(session)[0]
    first.content = _first_turn_text(body_tokens)
    first.num_tokens = body_tokens
    tokenizer = _word_tokenizer()
    augment_samples_with_tools(
        ChatSamples(chat_sessions=[session]),
        tools=_TOOLS,
        fraction=1.0,
        tokenizer=tokenizer,
        seeds=Seeds(0),
    )
    block = _WORDS_PER_TOOL * len(_TOOLS)
    assert first.num_tokens == max(body_tokens, block)
    assert len(tokenizer.encode(first.content)) + block == first.num_tokens
    assert _user_turns(session)[1].num_tokens == 2


def test_a_session_keeps_its_selection_whatever_the_sample_size() -> None:
    """Session i's selection depends only on i, so a dataset's tools on an
    earlier request, or more sessions, do not move it."""

    def selected(num_sessions: int) -> list[bool]:
        sessions = [_make_session(i) for i in range(num_sessions)]
        augment_samples_with_tools(
            ChatSamples(chat_sessions=sessions),
            tools=_TOOLS,
            fraction=0.5,
            tokenizer=None,
            seeds=Seeds(3),
        )
        return [_user_turns(s)[0].tools is not None for s in sessions]

    assert selected(12)[:4] == selected(4)
    assert any(selected(12)) and not all(selected(12))


_MANY_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": f"tool_{i}"}} for i in range(5)
]


def _augment_sessions(
    num_sessions: int,
    *,
    count: str | float | None,
    fraction: float = 1.0,
    seed: int = 0,
    tokenizer: MagicMock | None = None,
) -> list[ChatSession]:
    sessions = [_make_session(i) for i in range(num_sessions)]
    augment_samples_with_tools(
        ChatSamples(chat_sessions=sessions),
        tools=_MANY_TOOLS,
        fraction=fraction,
        tokenizer=tokenizer,
        count=count,
        seeds=Seeds(seed),
    )
    return sessions


def test_unset_count_sends_the_whole_list(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without a count, every selected session shares the full list, exactly
    as a count pinned to the list's length would send it."""
    with caplog.at_level(logging.INFO):
        unset = _augment_sessions(
            50, count=None, fraction=0.5, tokenizer=_word_tokenizer()
        )
    pinned = _augment_sessions(
        50, count=len(_MANY_TOOLS), fraction=0.5, tokenizer=_word_tokenizer()
    )
    for a, b in zip(unset, pinned, strict=True):
        assert [m.tools for m in a.messages] == [m.tools for m in b.messages]
        assert [m.content for m in a.messages] == [
            m.content for m in b.messages
        ]
    offered = {
        id(m.tools) for s in unset for m in s.messages if m.tools is not None
    }
    assert len(offered) == 1
    block = _WORDS_PER_TOOL * len(_MANY_TOOLS)
    assert f"attached 5 tools (~{block} tokens)" in caplog.text


def test_count_draws_a_prefix_once_per_session() -> None:
    """A session keeps one count across its turns, and sessions that draw the
    same count share one list object, so they render one block."""
    sessions = _augment_sessions(200, count="Cat(1, 3, 5)")
    by_count: dict[int, set[int]] = {}
    for session in sessions:
        turns = _user_turns(session)
        tools = turns[0].tools
        assert tools is not None
        assert all(m.tools is tools for m in turns)
        assert tools == _MANY_TOOLS[: len(tools)]
        by_count.setdefault(len(tools), set()).add(id(tools))
    assert set(by_count) == {1, 3, 5}
    assert all(len(ids) == 1 for ids in by_count.values())


def test_each_session_is_trimmed_by_its_own_block() -> None:
    sessions = _augment_sessions(
        50, count="DU(1, 4)", tokenizer=_word_tokenizer()
    )
    for session in sessions:
        first = _user_turns(session)[0]
        assert first.tools is not None
        block = _WORDS_PER_TOOL * len(first.tools)
        assert first.content == _first_turn_text(20 - block)
        assert first.num_tokens == 20


def test_single_turn_requests_draw_their_own_count() -> None:
    requests = [_make_request(_first_turn_text(30)) for _ in range(50)]
    augment_samples_with_tools(
        RequestSamples(requests=requests),
        tools=_MANY_TOOLS,
        fraction=1.0,
        tokenizer=_word_tokenizer(),
        count="U(1, 5)",
        seeds=Seeds(0),
    )
    counts = set()
    for request in requests:
        assert request.tools is not None
        counts.add(len(request.tools))
        block = _WORDS_PER_TOOL * len(request.tools)
        assert request.prompt_formatted == _first_turn_text(30 - block)
    assert len(counts) > 1


def test_count_does_not_change_the_selection() -> None:
    def selected(count: str | None) -> list[int | None]:
        sessions = _augment_sessions(300, count=count, fraction=0.4, seed=11)
        return [s.id for s in sessions if _user_turns(s)[0].tools is not None]

    assert selected(None) == selected("Cat(1:0.3, 4:0.7)")


def test_a_session_keeps_its_count_whatever_the_sample_size() -> None:
    def counts(num_sessions: int) -> list[int]:
        sessions = _augment_sessions(num_sessions, count="DU(1, 5)")
        return [len(_user_turns(s)[0].tools or []) for s in sessions]

    assert counts(12)[:4] == counts(4)


def test_count_is_reproducible_under_a_seed() -> None:
    def counts(seed: int) -> list[int]:
        sessions = _augment_sessions(100, count="DU(1, 5)", seed=seed)
        return [len(_user_turns(s)[0].tools or []) for s in sessions]

    assert counts(3) == counts(3)
    assert counts(3) != counts(4)


def test_weighted_count_draws_the_weighted_mix() -> None:
    sessions = _augment_sessions(2000, count="Cat(2:0.2, 5:0.8)")
    small = sum(len(_user_turns(s)[0].tools or []) == 2 for s in sessions)
    # Loose bound: Binomial(2000, 0.2) essentially never leaves 400 +/- 80.
    assert 320 < small < 480


def test_count_summary_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        _augment_sessions(20, count=3, tokenizer=_word_tokenizer())
    block = _WORDS_PER_TOOL * 3
    assert "p10/p50/p90 3/3/3 tools" in caplog.text
    assert f"block p50/mean/max ~{block}/{block}/{block} tokens" in caplog.text


@pytest.mark.parametrize(
    ("count", "match"),
    [
        pytest.param("Cat(1:0.5, 6:0.5)", "can draw 6", id="cat-overdraw"),
        pytest.param("DU(2, 6)", "can draw 6", id="du-overdraw"),
        pytest.param("U(1, 5.6)", "can draw 6", id="u-rounds-over"),
        pytest.param(9, "can draw 9", id="constant-overdraw"),
        pytest.param("Cat(2, 3.5)", "whole numbers", id="cat-fractional"),
        pytest.param(float("inf"), "finite", id="constant-inf"),
        pytest.param(float("nan"), "finite", id="constant-nan"),
        pytest.param("DU(0, 3)", "must be >= 1", id="zero"),
        pytest.param("N(3, 1)", "NormalDistribution", id="normal"),
        pytest.param("NB(2, 0.5)", "NegativeBinomial", id="neg-binomial"),
    ],
)
def test_rejects_counts_outside_the_tools(
    count: str | float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _augment_sessions(1, count=count)


def test_tools_count_flag_is_parsed() -> None:
    args = parse_args(
        [
            "--model",
            "m",
            "--tools",
            json.dumps(_TOOLS),
            "--tools-count",
            "Cat(8:0.1, 23:0.9)",
        ]
    )
    assert args.tools_count == "Cat(8:0.1, 23:0.9)"
    assert parse_args(["--model", "m"]).tools_count is None


def test_tools_count_requires_tools() -> None:
    with pytest.raises(ValueError, match="--tools-count requires --tools"):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", "tools_count": "DU(1, 3)"}
        )
