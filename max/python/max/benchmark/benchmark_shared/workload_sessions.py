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

"""Per-session dump of the requests a multi-turn workload would send.

Each prompt is a list of spans ``(kind, index, tokens)`` in wire order, with
token counts as the client counts them (no chat-template overhead):

- ``tools``: the rendered tool block, the same for every session with tools.
- ``sys``: the shared system prompt; ``index`` is its variant. Shorter
  variants are token prefixes of longer ones.
- ``user``: the session's own user text of turn ``index``.
- ``assistant``: the reply the server generates for turn ``index``, which the
  client sends back in later prompts.
- ``placeholder``: the dataset text standing in for the reply of a warm-up
  prefix turn ``index``, built locally and never generated.

The turns follow ``chat_session_driver`` and ``prerun_warmup_turns``. A reply
is counted at its drawn length, which ``ignore_eos`` makes exact.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizerBase

from .datasets import tool_augmentation
from .datasets.types import ChatSamples, ChatSession, SessionMessage

# A body drawn too short for a system prompt opens with the marker itself.
_LEADING_MARKER = re.compile(r"\[\d+\] ")

Span = tuple[str, int, int]


@dataclass
class TurnRequest:
    """One request of a session."""

    turn: int
    prompt_tokens: int
    new_input_tokens: int
    max_output_tokens: int
    # Sleep after the previous reply, before this request is sent.
    delay_s: float
    spans: list[Span]


@dataclass
class SessionDump:
    """One session, in the order the client starts it."""

    order: int
    session_id: int | None
    warmup: bool
    prefix_turns: int
    tools: bool
    # Fired before the measured window; its reply is discarded.
    warmup_request: TurnRequest | None
    turns: list[TurnRequest]


@dataclass
class PrimerRequest:
    """A ``--warm-shared-prefix`` request, sent before everything else."""

    tools: bool
    sys_variant: int
    sys_tokens: int


@dataclass
class WorkloadSessions:
    """Everything a replay needs to rebuild the client's requests."""

    max_concurrency: int | None
    max_concurrent_conversations: int | None
    context_limit: int
    max_output_len: int | None
    tool_block_tokens: int
    primers: list[PrimerRequest]
    sessions: list[SessionDump]


def _cap(output_len: int, max_output_len: int | None) -> int:
    if max_output_len is None:
        return output_len
    return min(output_len, max_output_len)


def _first_message_spans(
    message: SessionMessage,
    sys_texts: Sequence[str],
    tool_block_tokens: int,
    tokenizer: PreTrainedTokenizerBase,
) -> list[Span]:
    spans: list[Span] = []
    own = message.num_tokens
    if message.tools:
        # The tool block is carved out of the first turn's drawn length.
        spans.append(("tools", 0, tool_block_tokens))
        own -= tool_block_tokens
        if own <= 0:
            return spans
    if sys_texts and not _LEADING_MARKER.match(message.content):
        whole = [
            i for i, t in enumerate(sys_texts) if message.content.startswith(t)
        ]
        if whole:
            # The longest prompt the message opens with, however the body
            # follows it.
            variants = [max(whole, key=lambda i: len(sys_texts[i]))]
            sys_text = sys_texts[variants[0]]
        else:
            # A tool carve-out can cut the prompt itself short; the fitted
            # generator joins it to the body by a blank line, which its
            # template never contains.
            sys_text = message.content.split("\n\n", 1)[0]
            variants = [
                i for i, t in enumerate(sys_texts) if t.startswith(sys_text)
            ]
        if len(variants) != 1:
            # Only the fitted multi-turn generator joins them that way.
            raise ValueError(
                f"first message opens with {sys_text[-80:]!r}, which matches"
                f" {len(variants)} shared system prompts, not one; the dump"
                " reads a system prompt only where a blank line joins it to"
                " the body"
            )
        sys_tokens = len(tokenizer.encode(sys_text, add_special_tokens=False))
        if sys_tokens > own:
            raise ValueError(
                f"system prompt of {sys_tokens} tokens exceeds the first"
                f" message's {own} own tokens"
            )
        spans.append(("sys", variants[0], sys_tokens))
        own -= sys_tokens
    if own > 0:
        spans.append(("user", 0, own))
    return spans


def _user_spans(
    messages: Sequence[SessionMessage], idx: int, first: list[Span]
) -> list[Span]:
    return first if idx == 0 else [("user", idx // 2, messages[idx].num_tokens)]


def _warmup_request(
    session: ChatSession,
    first: list[Span],
    context_limit: int,
    max_output_len: int | None,
) -> TurnRequest | None:
    """The one request ``prerun_warmup_turns`` fires for ``session``."""
    messages = session.messages
    spans: list[Span] = []
    chat_len = 0
    idx = 0
    request = None
    while idx < session.prefix_turns * 2 and idx + 1 < len(messages):
        chat_len += messages[idx].num_tokens
        output_len = messages[idx + 1].num_tokens
        if chat_len + output_len > context_limit:
            break
        spans += _user_spans(messages, idx, first)
        request = TurnRequest(
            turn=idx // 2,
            prompt_tokens=chat_len,
            new_input_tokens=messages[idx].num_tokens,
            max_output_tokens=_cap(output_len, max_output_len),
            delay_s=0.0,
            spans=list(spans),
        )
        spans.append(("placeholder", idx // 2, output_len))
        chat_len += output_len
        idx += 2
    return request


def _measured_turns(
    session: ChatSession,
    first: list[Span],
    context_limit: int,
    max_output_len: int | None,
) -> list[TurnRequest]:
    """The requests ``chat_session_driver`` sends for ``session``."""
    messages = session.messages
    prefix_end = session.prefix_turns * 2
    spans: list[Span] = []
    chat_len = 0
    idx = 0
    while idx < prefix_end and idx + 1 < len(messages):
        chat_len += messages[idx].num_tokens
        output_len = messages[idx + 1].num_tokens
        if chat_len + output_len > context_limit:
            return []
        spans += _user_spans(messages, idx, first)
        spans.append(("placeholder", idx // 2, output_len))
        chat_len += output_len
        idx += 2
    if idx < prefix_end:
        return []

    turns: list[TurnRequest] = []
    delay_s = 0.0
    while idx + 1 < len(messages):
        chat_len += messages[idx].num_tokens
        output_len = _cap(messages[idx + 1].num_tokens, max_output_len)
        # Tool-result framing depends on the replies, so a dry run cannot
        # charge it here.
        if chat_len + output_len > context_limit:
            break
        spans += _user_spans(messages, idx, first)
        turns.append(
            TurnRequest(
                turn=idx // 2,
                prompt_tokens=chat_len,
                new_input_tokens=messages[idx].num_tokens,
                max_output_tokens=output_len,
                delay_s=delay_s,
                spans=list(spans),
            )
        )
        spans.append(("assistant", idx // 2, output_len))
        chat_len += output_len
        delay_s = (messages[idx + 1].delay_until_next_message or 0.0) / 1000
        idx += 2
    return turns


def build_workload_sessions(
    samples: ChatSamples,
    ordered_sessions: Sequence[ChatSession],
    warmup_ids: set[int | None],
    *,
    tokenizer: PreTrainedTokenizerBase,
    tools: list[dict[str, Any]] | None,
    warm_shared_prefix: bool,
    max_concurrency: int | None,
    max_concurrent_conversations: int | None,
    max_output_len: int | None,
    est_ttft_ms: float,
    est_tpot_ms: float,
) -> WorkloadSessions:
    """Builds the dump of ``ordered_sessions``, already in launch order."""
    for s in ordered_sessions:
        if s.prefix_turns == 0:
            continue
        prev = s.messages[s.prefix_turns * 2 - 1]
        window_ms = (
            (prev.delay_until_next_message or 0.0)
            + est_ttft_ms
            + est_tpot_ms * prev.num_tokens
        )
        if window_ms > 0:
            raise NotImplementedError(
                f"warm-up session {s.id} opens with a random phase-spread"
                f" sleep in [0, {window_ms:.0f}] ms, which a dump cannot fix"
                " in advance"
            )
    tool_block_tokens = (
        tool_augmentation.tool_block_tokens(tokenizer, tools) if tools else 0
    )
    sys_texts = [c.text for c in samples.shared_contexts]
    context_limit = int(tokenizer.model_max_length)
    sessions: list[SessionDump] = []
    for order, session in enumerate(ordered_sessions):
        first = _first_message_spans(
            session.messages[0], sys_texts, tool_block_tokens, tokenizer
        )
        sessions.append(
            SessionDump(
                order=order,
                session_id=session.id,
                warmup=session.id in warmup_ids,
                prefix_turns=session.prefix_turns,
                tools=bool(session.messages[0].tools),
                warmup_request=_warmup_request(
                    session, first, context_limit, max_output_len
                ),
                turns=_measured_turns(
                    session, first, context_limit, max_output_len
                ),
            )
        )
    primers: list[PrimerRequest] = []
    if warm_shared_prefix:
        tool_variants = sorted({s.tools for s in sessions})
        primers = [
            PrimerRequest(
                tools=with_tools, sys_variant=v, sys_tokens=c.num_tokens
            )
            for v, c in enumerate(samples.shared_contexts)
            for with_tools in tool_variants
        ]
    return WorkloadSessions(
        max_concurrency=max_concurrency,
        max_concurrent_conversations=max_concurrent_conversations,
        context_limit=context_limit,
        max_output_len=max_output_len,
        tool_block_tokens=tool_block_tokens,
        primers=primers,
        sessions=sessions,
    )


def write_workload_sessions(dump: WorkloadSessions, path: str | Path) -> None:
    """Writes ``dump`` as JSON to ``path``."""
    Path(path).write_text(json.dumps(dataclasses.asdict(dump)) + "\n")
