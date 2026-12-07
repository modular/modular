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

"""Dataset-agnostic tool-definition mixing for benchmark workloads.

Attaches an OpenAI ``tools`` list to a fraction of already-sampled requests or
chat sessions, so a workload can carry the share of tool-calling traffic
production sees -- the quantity ``maxserve.tool_call.requests`` reports.

Selection is per session, unlike ``response_format_augmentation``'s per turn.
Chat templates such as MiniMax M3's render tool definitions into the system
block, ahead of the conversation, so a session that toggled tools between turns
would change its prompt from that block onward and miss the prefix cache on
every toggle. An agent sends the same tools on every turn it takes.

An optional tool-count distribution varies the block between sessions: each
selected session draws a count k once and sends the first k tools on every
turn, so sessions that draw the same k share one block and its cached prefix.
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .chat_judge import ChatJudgeChatSamples
from .distribution import (
    BaseDistribution,
    CategoricalDistribution,
    ConstantDistribution,
    DiscreteUniformDistribution,
    DistributionParameter,
    UniformDistribution,
)
from .types import ChatSamples, RequestSamples, Samples

logger = logging.getLogger(__name__)


def augment_samples_with_tools(
    samples: Samples,
    *,
    tools: Sequence[Mapping[str, Any]],
    fraction: float,
    tokenizer: PreTrainedTokenizerBase | None,
    seed: int | None = None,
    count: DistributionParameter | None = None,
) -> None:
    """Attach ``tools`` to a fraction of already-sampled requests/sessions.

    The rendered tool definitions are carved out of the prompt they join rather
    than added on top of it: the first user turn of a selected session, or a
    selected single-turn string prompt, is trimmed by the block's token cost
    while its drawn length stays put. A prompt shorter than the block is sent
    as the block alone, and its recorded length grows to the block's. An
    input-length distribution fitted to production traffic already includes
    the tools its clients send, so adding the block on top would inflate
    processed tokens per minute. Single-turn prompts already split into chat
    messages are sent untrimmed.

    A single-turn request whose dataset already attached its own tools keeps
    them, and is neither selected nor trimmed.

    With ``count`` set, each selected session or request draws a tool count k
    once and sends the first k of ``tools``. Sessions that draw the same k
    share one list object and one block, and each is trimmed by its own
    block's cost. The draws come from a stream of their own, so setting
    ``count`` does not change which sessions or requests are selected.

    ``ignore_eos`` is left as drawn. With the default ``tool_choice`` of auto,
    MAX Serve enforces its tool grammar only between a call's start and end
    tags, so generating past a finished call runs unconstrained instead of
    tripping the matcher the way a satisfied ``response_format`` does.

    Args:
        samples: Already-sampled requests or chat sessions, mutated in place.
        tools: The OpenAI ``tools`` list to attach.
        fraction: Fraction (0.0-1.0) of requests (single-turn) or chat sessions
            (multi-turn) to attach it to. A selected session carries it on
            every user turn.
        tokenizer: Sizes the rendered tool block for the prompt carve-out.
            Without one the carve-out is skipped, and the prompt grows by the
            block.
        seed: Seed for this function's own RNGs, so the selection and tool
            counts are reproducible without displacing the draws any later
            augmentation makes.
        count: Distribution of the tool count k, drawn once per selected
            session or request and rounded to an integer. Must be a constant,
            ``Cat``, ``DU`` or ``U`` distribution whose values all round into
            [1, ``len(tools)``]. ``None`` sends the whole list.

    Raises:
        ValueError: If ``fraction`` is outside [0, 1], ``tools`` is empty, or
            ``count`` is unbounded or can draw a count outside
            [1, ``len(tools)``].
        TypeError: If ``samples`` is neither ``RequestSamples`` nor
            ``ChatSamples``.
    """
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"tools_fraction must be in [0, 1], got {fraction}")
    if not tools:
        raise ValueError("tools must hold at least one tool definition")
    count_dist = BaseDistribution.from_distribution_parameter(count)
    if count_dist is not None:
        _check_count_bounds(count_dist, len(tools))
    if fraction == 0:
        logger.info(
            "Tool mixing: fraction is 0, leaving the workload tool-free"
        )
        return

    tool_list = [dict(tool) for tool in tools]
    blocks = _ToolBlocks(tool_list, tokenizer, count_dist, seed)
    # Salted so a run mixing tools and response_format under one seed does not
    # draw both selections from the same stream, which would correlate them.
    rng = random.Random(None if seed is None else f"tools-{seed}")

    max_context = tokenizer.model_max_length if tokenizer is not None else None
    if isinstance(samples, RequestSamples):
        selected = 0
        grown = 0
        over_context = 0
        kept_dataset_tools = 0
        untrimmed = 0
        for request in samples.requests:
            if request.tools:
                kept_dataset_tools += 1
                continue
            if rng.random() >= fraction:
                continue
            request.tools, block_tokens = blocks.draw()
            selected += 1
            if tokenizer is None:
                continue
            if isinstance(request.prompt_formatted, str):
                request.prompt_formatted = _trim_tail(
                    tokenizer, request.prompt_formatted, block_tokens
                )
                if request.prompt_len < block_tokens:
                    request.prompt_len = block_tokens
                    grown += 1
                    if (
                        max_context is not None
                        and request.prompt_len + (request.output_len or 0)
                        > max_context
                    ):
                        over_context += 1
            else:
                untrimmed += 1
        logger.info(
            "Tool mixing: attached %s to %d/%d requests",
            blocks.describe(),
            selected,
            len(samples.requests),
        )
        if kept_dataset_tools:
            logger.warning(
                "Tool mixing: %d requests already carry their dataset's tools;"
                " kept those instead of --tools",
                kept_dataset_tools,
            )
        if untrimmed:
            logger.warning(
                "Tool mixing: %d selected prompts are chat messages, which are"
                " not trimmed, so each grows by %s",
                untrimmed,
                blocks.block_phrase(),
            )
        _warn_grown(grown, over_context, blocks.block_phrase(), "requests")
    elif isinstance(samples, ChatJudgeChatSamples):
        # chat_judge_session_driver builds its own requests and never reads the
        # per-turn field, so attaching here would be reported but never sent.
        logger.warning(
            "Tool mixing: skipping chat-judge workload; its driver does not"
            " send tools."
        )
    elif isinstance(samples, ChatSamples):
        selected_sessions = 0
        tool_turns = 0
        total_turns = 0
        grown = 0
        over_context = 0
        for session in samples.chat_sessions:
            user_turns = [m for m in session.messages if m.source == "user"]
            total_turns += len(user_turns)
            if not user_turns or rng.random() >= fraction:
                continue
            session_tools, block_tokens = blocks.draw()
            for message in user_turns:
                message.tools = session_tools
            if tokenizer is not None:
                first = user_turns[0]
                first.content = _trim_tail(
                    tokenizer, first.content, block_tokens
                )
                if first.num_tokens < block_tokens:
                    first.num_tokens = block_tokens
                    grown += 1
                    if (
                        max_context is not None
                        and sum(m.num_tokens for m in session.messages)
                        > max_context
                    ):
                        over_context += 1
            selected_sessions += 1
            tool_turns += len(user_turns)
        # Sessions are selected but production reports requests; turn counts
        # vary by session, so the two shares can differ.
        logger.info(
            "Tool mixing: attached %s to %d/%d chat sessions, %d/%d user"
            " turns (%.1f%% of requests)",
            blocks.describe(),
            selected_sessions,
            len(samples.chat_sessions),
            tool_turns,
            total_turns,
            100.0 * tool_turns / total_turns if total_turns else 0.0,
        )
        _warn_grown(grown, over_context, blocks.block_phrase(), "sessions")
    else:
        raise TypeError(f"Unsupported samples type: {type(samples)}")


class _ToolBlocks:
    """Hands out the tool list and block cost each selected unit sends.

    One list object and one token count per distinct tool count, so units
    that draw the same count send the same block.
    """

    def __init__(
        self,
        tools: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase | None,
        count: BaseDistribution | None,
        seed: int | None,
    ) -> None:
        self._tools = tools
        self._tokenizer = tokenizer
        self._count = count
        # Separate from the selection stream, so drawing counts does not move
        # which units are selected.
        self._rng = np.random.RandomState(
            None
            if seed is None
            else random.Random(f"tools-count-{seed}").getrandbits(32)
        )
        self._lists: dict[int, list[dict[str, Any]]] = {}
        self._tokens: dict[int, int] = {}
        self._drawn_counts: list[int] = []
        self._drawn_tokens: list[int] = []
        if count is None:
            self._block(len(tools))

    def _block(self, k: int) -> tuple[list[dict[str, Any]], int]:
        if k not in self._lists:
            self._lists[k] = (
                self._tools if k == len(self._tools) else self._tools[:k]
            )
            self._tokens[k] = _tool_block_tokens(
                self._tokenizer, self._lists[k]
            )
        return self._lists[k], self._tokens[k]

    def draw(self) -> tuple[list[dict[str, Any]], int]:
        """Returns the next selected unit's tool list and its block tokens."""
        if self._count is None:
            return self._block(len(self._tools))
        k = round(self._count.sample_value(self._rng))
        tools, tokens = self._block(k)
        self._drawn_counts.append(k)
        self._drawn_tokens.append(tokens)
        return tools, tokens

    def describe(self) -> str:
        """Summarizes the attached tools for the mixing log line."""
        if self._count is None:
            k = len(self._tools)
            return f"{k} tools (~{self._tokens[k]} tokens)"
        if not self._drawn_counts:
            return "no tools"
        counts = np.array(self._drawn_counts)
        tokens = np.array(self._drawn_tokens)
        p10, p50, p90 = np.percentile(counts, [10, 50, 90], method="nearest")
        return (
            f"p10/p50/p90 {p10}/{p50}/{p90} tools (mean"
            f" {counts.mean():.1f}, max {counts.max()}; block p50/mean/max"
            f" ~{np.percentile(tokens, 50, method='nearest')}/"
            f"{tokens.mean():.0f}/{tokens.max()} tokens)"
        )

    def block_phrase(self) -> str:
        """Names the tool block in a warning."""
        if self._count is None:
            k = len(self._tools)
            return f"the ~{self._tokens[k]}-token tool block"
        return "its tool block"


def _check_count_bounds(count: BaseDistribution, num_tools: int) -> None:
    """Rejects a tool-count distribution that can draw outside the tools."""
    low: float
    high: float
    if isinstance(count, (ConstantDistribution, CategoricalDistribution)):
        values = (
            [count.value]
            if isinstance(count, ConstantDistribution)
            else list(count.values)
        )
        non_finite = [v for v in values if not math.isfinite(v)]
        if non_finite:
            raise ValueError(
                f"tools_count values must be finite, got {non_finite}"
            )
        fractional = [v for v in values if v != int(v)]
        if fractional:
            raise ValueError(
                f"tools_count values must be whole numbers, got {fractional}"
            )
        low, high = min(values), max(values)
    elif isinstance(count, (DiscreteUniformDistribution, UniformDistribution)):
        low, high = count.lower, count.upper
    else:
        raise ValueError(
            "tools_count must be a bounded distribution (a constant, Cat, DU"
            f" or U), got {type(count).__name__}"
        )
    # Draws are rounded, and rounding is monotonic, so every draw falls within
    # the rounded bounds. The check can reject a distribution that never
    # reaches a bound, such as U(1, 5.5) with 5 tools.
    if round(low) < 1:
        raise ValueError(f"tools_count can draw {round(low)}; it must be >= 1")
    if round(high) > num_tools:
        raise ValueError(
            f"tools_count can draw {round(high)}, more than the {num_tools}"
            " tools in --tools"
        )


def _tool_block_tokens(
    tokenizer: PreTrainedTokenizerBase | None, tools: list[dict[str, Any]]
) -> int:
    """Tokens the chat template spends rendering ``tools``.

    Measured as the difference between a probe conversation rendered with and
    without them, so it includes the template's own framing. Falls back to the
    tools' JSON when the template fails or renders nothing for them.
    """
    if tokenizer is None:
        return 0
    probe = [{"role": "user", "content": "x"}]
    try:
        with_tools = tokenizer.apply_chat_template(
            probe, tools=tools, tokenize=False, add_generation_prompt=True
        )
        without_tools = tokenizer.apply_chat_template(
            probe, tokenize=False, add_generation_prompt=True
        )
    # A tokenizer without a chat template raises ValueError, and a template can
    # raise jinja errors on tool shapes it does not expect.
    except Exception as e:
        logger.warning(
            "Tool mixing: chat template could not render tools (%s); sizing"
            " the block from its JSON instead",
            e,
        )
    else:
        assert isinstance(with_tools, str) and isinstance(without_tools, str)
        delta = len(
            tokenizer.encode(with_tools, add_special_tokens=False)
        ) - len(tokenizer.encode(without_tools, add_special_tokens=False))
        if delta > 0:
            return delta
    return len(tokenizer.encode(json.dumps(tools), add_special_tokens=False))


def _warn_grown(grown: int, over_context: int, block: str, unit: str) -> None:
    """Reports prompts that the tool block outgrew, once per workload."""
    if not grown:
        return
    logger.warning(
        "Tool mixing: %d %s open with a prompt shorter than %s, so each is"
        " sent as the block alone, longer than drawn and without its shared"
        " prefix",
        grown,
        unit,
        block,
    )
    if over_context:
        # The drivers still stop at the context limit; this says how often.
        logger.warning(
            "Tool mixing: %d of those %s now exceed the model's max context"
            " and will end early",
            over_context,
            unit,
        )


def _trim_tail(
    tokenizer: PreTrainedTokenizerBase, text: str, num_tokens: int
) -> str:
    """Drops ``num_tokens`` from the end of ``text``.

    The end, because a fitted first turn opens with the system prompt that
    sessions share. A block longer than the turn's body still trims into that
    prompt, and the session then misses the shared prefix.

    Only a window at the end is encoded, widened until it outsizes the cut, so
    the cost tracks the tokens dropped rather than the prompt's length.

    Encoding a suffix can merge tokens differently from encoding the whole
    text, but only in the window's first piece: the window starts inside a
    word, so that piece is a truncated word, while every later piece is a
    whole one and splits as it does in the whole text. Keeping the window
    ``margin`` tokens longer than the cut therefore leaves the differing
    tokens at least ``margin`` away from the dropped ones. That assumes no
    single word spans more than ``margin`` (32) tokens.

    The kept head is returned as the original characters rather than as a
    decode of the whole id sequence. A tokenizer is not obliged to round-trip
    text through ids unchanged, and re-rendering the head could quietly rewrite
    the shared system-prompt prefix the carve-out is meant to preserve.
    """
    if num_tokens <= 0:
        return text
    # Slack past the dropped tokens, so the strict exit test below leaves a
    # non-empty remainder to decode. Doubles as the widest word the suffix
    # assumption above tolerates.
    margin = 32
    # Seed the window at about eight characters per token, and widen it below
    # when the text packs more than that into each one.
    window = (num_tokens + margin) * 8
    while True:
        start = max(0, len(text) - window)
        ids = tokenizer.encode(text[start:], add_special_tokens=False)
        if start == 0 or len(ids) > num_tokens + margin:
            break
        window *= 2
    if num_tokens >= len(ids):
        return ""
    return text[:start] + tokenizer.decode(ids[:-num_tokens])
