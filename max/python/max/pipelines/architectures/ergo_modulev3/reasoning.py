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
"""Ergo reasoning parser."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from max.pipelines.lib.reasoning import Route, RoutedSpan, register
from max.pipelines.lib.tokenizer import convert_token_to_id
from max.pipelines.modeling.types import (
    ParsedReasoningDelta,
    PipelineTokenizer,
    ReasoningParser,
)

from .tokenizer import CALL_BEGIN, CALL_END, REASONING_END, REASONING_START

_TERMINATORS = ("<ctrl100>", "<eos>")


@register("ergo")
class ErgoReasoningParser(ReasoningParser):
    """Splits Ergo output into reasoning and content by token id.

    The generation prompt ends in ``<ctrl1>``, so a turn starts in reasoning,
    and ``<ctrl2>`` ends it; ``enable_thinking=false`` writes the ``<ctrl2>``
    into the prompt. A ``<ctrl1>`` in the content opens another block.

    A ``<ctrl3>`` also ends reasoning, and goes with its frame to the tool
    parser: under a tool grammar, ``GrammarEnforcementState`` leaves the
    thinking region at the call marker and constrains a call from there, so
    the parser ends reasoning where the grammar does. A request without a
    tool region (a ``response_format`` alone, or no tools) keeps the
    thinking region until ``<ctrl2>``, but the parser cannot tell it apart,
    so there the frame and the reasoning after it go to content. vLLM never
    meets this case, because its strict thinking masks ``<ctrl3>`` inside
    reasoning; its parsers, and the format spec on Mach, keep such a frame
    as reasoning.

    A ``<ctrl4>`` that closes no call, and a ``<ctrl2>`` with no reasoning
    open, are dropped, as vLLM's Python parser (``vllm/parser/ergo.py``)
    drops them; its Rust parser keeps them as text. A ``<ctrl1>`` inside a
    call lifts what follows it, up to ``<ctrl2>``, out as reasoning and leaves
    the call whole. That is this parser's own choice: no reference defines it,
    and a tool grammar never lets a special token into a call.
    """

    REASONING_START: ClassVar[str] = REASONING_START
    REASONING_END: ClassVar[str] = REASONING_END

    def __init__(
        self,
        start_id: int,
        end_id: int,
        call_ids: tuple[int, int],
        terminator_ids: Sequence[int],
    ) -> None:
        self._start = start_id
        self._end = end_id
        self._call_begin, self._call_end = call_ids
        self._terminators = frozenset(terminator_ids)
        self.reset()

    def reset(self) -> None:
        """Forgets the call the last request left open."""
        self._in_call = False

    def stream(
        self,
        delta_token_ids: Sequence[int],
        is_currently_reasoning: bool = True,
    ) -> ParsedReasoningDelta:
        """Routes each token of a delta to reasoning, content or nothing."""
        reasoning = is_currently_reasoning
        routes: list[Route] = []
        for token_id in delta_token_ids:
            if token_id == self._start:
                reasoning = True
                routes.append(Route.DROP)
            elif token_id == self._end:
                reasoning = False
                routes.append(Route.DROP)
            elif token_id == self._call_begin:
                # TODO(alycm): end reasoning here only when the request has a
                # tool region, as the grammar does. ReasoningParser gets no
                # request fields; the serving loop knows (a tool grammar sets
                # ``context.grammar``, a schema alone does not) and must pass
                # it to the parser.
                reasoning = False
                self._in_call = True
                routes.append(Route.CONTENT)
            elif token_id == self._call_end:
                routes.append(self._route_call_end(reasoning))
            else:
                routes.append(Route.REASONING if reasoning else Route.CONTENT)
        return ParsedReasoningDelta(
            span=RoutedSpan(routes, {}, {}),
            is_still_reasoning=reasoning,
        )

    def _route_call_end(self, reasoning: bool) -> Route:
        if reasoning or not self._in_call:
            return Route.DROP
        self._in_call = False
        return Route.CONTENT

    def will_reason_after_prompt(
        self,
        prompt_token_ids: Sequence[int],
    ) -> bool:
        """Returns whether the prompt leaves a reasoning block open.

        The last ``<ctrl1>``, ``<ctrl2>``, ``<ctrl3>`` or terminator in the
        prompt decides, since each of those ends or opens reasoning in
        :meth:`stream` too. A prompt with none of them, such as a raw
        ``/v1/completions`` prompt, is answered as content.
        """
        closers = {self._end, self._call_begin, *self._terminators}
        for token_id in reversed(prompt_token_ids):
            if token_id == self._start:
                return True
            if token_id in closers:
                return False
        return False

    @classmethod
    async def from_tokenizer(
        cls,
        tokenizer: PipelineTokenizer[Any, Any, Any],
    ) -> ErgoReasoningParser:
        """Constructs a reasoning parser from a tokenizer."""
        markers = (
            REASONING_START,
            REASONING_END,
            CALL_BEGIN,
            CALL_END,
            *_TERMINATORS,
        )
        ids = [await convert_token_to_id(tokenizer, m) for m in markers]
        missing = [m for m, i in zip(markers, ids, strict=True) if i is None]
        if missing:
            raise ValueError(
                f"{cls.__name__} could not locate {missing} in the tokenizer"
            )
        start, end, call_begin, call_end, *terminators = [
            i for i in ids if i is not None
        ]
        return cls(start, end, (call_begin, call_end), terminators)

    @classmethod
    async def reasoning_end_token_id(
        cls,
        tokenizer: PipelineTokenizer[Any, Any, Any],
    ) -> int | None:
        """Returns the id of ``<ctrl2>``."""
        return await convert_token_to_id(tokenizer, REASONING_END)
