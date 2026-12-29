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
"""Turn a model's raw text stream into structured generative-AI chunks.

A text generator emits plain characters. Reasoning models wrap their
chain-of-thought in delimiters and tool-calling models emit marker grammars, so
recovering assistant text, reasoning, and tool calls means parsing that
character stream back apart. That parsing belongs here, next to the pipeline
that knows which model it is serving, rather than in the serving layer.

A response is a sequence of *spans* -- reasoning, assistant text, tool-call
regions -- each bounded by markers in the text, and spans terminate each other:
a tool region opening inside a thinking block ends that block, which is how
Kimi K2.5 leaves reasoning it never closed. Spans also repeat, so one turn can
interleave several of each ("interleaved thinking"). One scanner therefore walks
the stream tracking the span it is inside and the markers that can end it,
holding back partial marker matches across chunk boundaries. Markers are
patterns, as some models' tags carry attributes.

Splitting spans is cascade's job because it knows the model; deciding what a
tool-call region *means* is not. Each region goes verbatim, markers included, to
the model's parser from the MAX pipelines tool-parser registry
(:mod:`max.pipelines.lib.tool_parsing`), so cascade shares the exact call
parsing and argument diffing the main MAX Serve path uses and per-model tool
grammars live in exactly one place.

Everything is parsed incrementally, including for a client that asked for a
whole response rather than a stream -- a non-streaming caller just accumulates
the same chunks. One parse path means the streaming and non-streaming responses
cannot disagree.
"""

from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Mapping,
    Sequence,
)
from enum import Enum
from typing import Annotated, Literal

import regex
from max.experimental.cascade.core import Worker, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIReasoningChunk,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    RawTextChunk,
)

# Importing the module registers the "echo" tool parser (used by the echo
# pipeline) so it resolves in whatever process runs this parsing -- including
# the parser worker, which imports this module but not the pipeline.
from max.experimental.cascade.pipelines import echo_tool_parser  # noqa: F401
from max.pipelines.lib.tool_parsing import create as resolve_tool_parser
from max.pipelines.modeling.types import ToolParser
from pydantic import BaseModel, StringConstraints

# Every delimiter is a pattern (for the third-party ``regex`` module, which
# reports partial matches) the scanner searches for. An empty pattern matches at
# every position, so absence is spelled ``None`` rather than "".
_Delimiter = Annotated[str, StringConstraints(min_length=1)]


class ChatParserConfig(BaseModel):
    """How to split one model's raw text into reasoning, content, and tool calls.

    A default-constructed config describes a plain text generator: no reasoning,
    no tool calls, so every character becomes assistant text. A pipeline builds
    the config for its model once, at construction, and hands it to the parser
    worker; it is never visible above the pipeline.
    """

    model_config = {"frozen": True}

    reasoning_start: _Delimiter | None = None
    """Pattern that opens a reasoning region (e.g. ``"<think>"``).

    Leave ``None`` when the model omits the opening tag because the chat
    template already emitted it; pair that with ``starts_in_reasoning=True``.
    """

    reasoning_end: _Delimiter | None = None
    """Pattern that closes a reasoning region (e.g. ``"</think>"``).

    Reasoning parsing is enabled only when this is set: without a closing
    delimiter an opened reasoning region could never end, so a model that
    emits one would have its whole turn swallowed as reasoning. A tool region
    opening also ends reasoning, so a model that skips this delimiter on its
    way into a tool call still parses.
    """

    drop: _Delimiter | None = None
    """Pattern for markup removed from reasoning and content without ending
    either, such as Kimi K3's frames other than ``think``."""

    starts_in_reasoning: bool = False
    """Whether the response begins inside a reasoning region (no opening tag)."""

    tool_parser: str | None = None
    """Name of a registered :class:`~max.pipelines.modeling.types.ToolParser`
    (see :mod:`max.pipelines.lib.tool_parsing`) used to extract tool calls.
    ``None`` disables tool parsing.

    The named parser also declares the markers bounding a tool-call region,
    which is how the scanner knows where that span starts and ends."""

    @property
    def reasoning_enabled(self) -> bool:
        """Whether reasoning splitting is configured and can start."""
        return self.reasoning_end is not None and (
            self.starts_in_reasoning or self.reasoning_start is not None
        )


class _Span(Enum):
    """One region of a response, distinguished by how its text is delivered."""

    REASONING = "reasoning"
    CONTENT = "content"
    TOOL = "tool"


# Patterns that end a span, each paired with the span it opens. A pattern that
# leads back to its own span drops its match.
_Transitions = Mapping[_Span, list[tuple[str, _Span]]]


def _tool_region(parser: ToolParser) -> tuple[str | None, str | None]:
    """Return the markers bounding one tool-call region, as ``parser`` declares.

    Section-wrapped grammars (Kimi K2.5, DeepSeek V3) declare an outer pair
    that
    brackets every call in a region. Flat grammars (Gemma 4, GLM) declare only
    per-call markers, and a per-call closer is not a region boundary because
    calls repeat back to back, so those regions run to the end of the turn.

    Markers are read by attribute rather than by class so that any parser
    declaring them takes part, mirroring how the serving layer discovers the
    same tags for grammar enforcement. A parser declaring none gets
    ``(None, None)``: its region cannot be delimited from the outside.
    """
    section_begin = getattr(parser, "SECTION_BEGIN", "")
    section_end = getattr(parser, "SECTION_END", "")
    if section_begin and section_end:
        return section_begin, section_end
    return getattr(parser, "CALL_BEGIN", "") or None, None


def _span_transitions(
    config: ChatParserConfig,
    region_start: str | None,
    region_end: str | None,
) -> tuple[_Transitions, _Span]:
    """Build one model's span grammar: how to leave each span, and where to start.

    Every rule the models need falls out of this table. A span ends at its own
    closing delimiter, and equally at the marker that *begins* another span --
    the two together are what let a model open a tool region straight out of a
    thinking block it never closed. Because the table is a graph rather than a
    sequence, spans repeat, so no span is privileged as the first one and
    interleaved turns need no separate rule. Earlier entries win a tie at one
    position.
    """
    into_tool = (
        [(regex.escape(region_start), _Span.TOOL)] if region_start else []
    )
    transitions = {
        _Span.CONTENT: into_tool,
        _Span.REASONING: [],
        # A region with no declared closer runs to the end of the turn.
        _Span.TOOL: [(regex.escape(region_end), _Span.CONTENT)]
        if region_end
        else [],
    }
    if not config.reasoning_enabled:
        return transitions, _Span.CONTENT

    assert config.reasoning_end is not None
    transitions[_Span.REASONING] = [
        (config.reasoning_end, _Span.CONTENT),
        *into_tool,
    ]
    if config.reasoning_start:
        into_reasoning = (config.reasoning_start, _Span.REASONING)
        transitions[_Span.CONTENT] = [*into_tool, into_reasoning]
        # Only a section closer ends a section, so a reasoning delimiter in its
        # arguments is argument text. A region without one runs to the end
        # of the turn, unless reasoning interrupts it.
        if not region_end:
            transitions[_Span.TOOL] = [into_reasoning]
    if config.drop:
        for span in (_Span.CONTENT, _Span.REASONING):
            transitions[span] = [*transitions[span], (config.drop, span)]
    initial = _Span.REASONING if config.starts_in_reasoning else _Span.CONTENT
    return transitions, initial


class ChatChunkParser:
    """Incrementally parse a text stream into :data:`GenAIChunk` values.

    Walks the stream once, tracking the span it is inside and the markers that
    can end it, so reasoning, assistant text, and tool calls all come out of a
    single pass over a single buffer.
    """

    def __init__(
        self,
        config: ChatParserConfig,
        tool_schemas: Mapping[str, dict[str, object]] | None = None,
        tools_offered: bool = True,
        prompt_tokens: int = 0,
        report_tool_calls: bool = True,
    ) -> None:
        """Build a parser for one response.

        Args:
            config: The model's response format.
            tool_schemas: Per-tool parameter JSON Schemas, keyed by tool name.
                Schema-driven parsers (XML-style tag grammars) need these to
                stream typed argument bytes; raw-JSON parsers ignore them.
            tools_offered: Whether the request offered any tools. Tool parsing
                is skipped when it did not, so a stray marker in ordinary prose
                is not misread as a call.
            prompt_tokens: Prompt tokens the request consumed. Copied onto
                every chunk so the response formatter can report usage without
                a second tokenization.
            report_tool_calls: Whether parsed calls reach the response. A
                request with ``tool_choice: "none"`` still parses them, so
                their markup stays out of the content, and then drops them,
                as the FormatSpec path and the orchestrator do.
        """
        self._prompt_tokens = prompt_tokens
        self._report_tool_calls = report_tool_calls
        self._tool_parser = (
            resolve_tool_parser(config.tool_parser)
            if config.tool_parser and tools_offered
            else None
        )
        self._tool_schemas = dict(tool_schemas) if tool_schemas else None
        # A reset parser numbers its calls from 0 again; the offset keeps the
        # response's indices unique.
        self._tool_index_offset = self._next_tool_index = 0
        self._reset_tool_parser()

        region_start, region_end = (
            _tool_region(self._tool_parser)
            if self._tool_parser is not None
            else (None, None)
        )
        # A parser that declares no region start cannot have a span delimited
        # for it, so it owns the whole non-reasoning stream and decides for
        # itself which of that is content -- what it does on the MAX Serve
        # route. Such a model gets no interleaving; nothing marks its regions.
        self._emit_content = (
            self._emit_tool
            if self._tool_parser is not None and region_start is None
            else self._emit_text
        )
        transitions, self._span = _span_transitions(
            config, region_start, region_end
        )
        # One search per span, each exit a group named for its target: a span
        # has at most one exit to each. A span with no exits gets ``(?!)``,
        # which matches nothing, not even partially.
        self._exits = {
            span: regex.compile(
                "|".join(f"(?P<{to.name}>{pattern})" for pattern, to in exits)
                or "(?!)"
            )
            for span, exits in transitions.items()
        }
        self._buffer = ""
        # Tokens fed since the last chunk was emitted. The parser buffers
        # across deltas -- a delta can emit nothing while a marker might still
        # complete -- so a count cannot be attached to the delta that carried
        # it. It rides on the first chunk of the next flush instead, and later
        # chunks in that flush carry 0. Per-chunk values are lumpy; the sum
        # over a stream is exact, which is the invariant usage and the rate
        # metrics depend on.
        self._pending_num_tokens = 0

    def feed(self, text: str, num_tokens: int = 0) -> list[GenAIChunk]:
        """Parse one text delta into its reasoning / text / tool-call chunks."""
        self._buffer += text
        self._pending_num_tokens += num_tokens
        return self._drain(flush=False)

    def finish(self) -> list[GenAIChunk]:
        """Flush text held back across chunk boundaries, ending the open span."""
        chunks = self._drain(flush=True)
        # Tokens whose text never became a chunk -- an EOS, a trailing
        # delimiter -- have nothing left to ride on but an empty one.
        if self._pending_num_tokens:
            chunks.append(
                GenAITextChunk(
                    text="",
                    num_tokens=self._pending_num_tokens,
                    prompt_tokens=self._prompt_tokens,
                )
            )
            self._pending_num_tokens = 0
        return chunks

    def _drain(self, flush: bool) -> list[GenAIChunk]:
        chunks: list[GenAIChunk] = []
        # A partial match is a suffix that may still grow into a marker.
        while (
            match := self._exits[self._span].search(self._buffer, partial=True)
        ) is not None and not match.partial:
            assert match.lastgroup is not None
            target = _Span[match.lastgroup]
            self._emit(self._buffer[: match.start()], chunks)
            # A tool region's own markers belong to that region: the parser
            # matches on the opener, and needs the closer to know the last call
            # finished. So an opener stays at the head of the buffer for the
            # span it introduces, a closer is handed over before the span ends,
            # and any other marker -- meaningless downstream -- is dropped.
            if self._span is _Span.TOOL and target is _Span.CONTENT:
                self._emit_tool(match.group(), chunks)
            keep = match.start() if target is _Span.TOOL else match.end()
            self._buffer = self._buffer[keep:]
            if target is _Span.REASONING and self._span is _Span.TOOL:
                # Reasoning interrupts the call in progress. A parser that
                # reads all of the content is not reset: it may hold back
                # content, and it has no way to release it.
                self._reset_tool_parser()
            self._span = target

        # A partial match is a suffix that may still grow into a marker, so
        # hold it back rather than emit marker bytes as text.
        sendable = (
            len(self._buffer) if flush or match is None else match.start()
        )
        self._emit(self._buffer[:sendable], chunks)
        self._buffer = self._buffer[sendable:]
        return self._attribute(chunks)

    def _reset_tool_parser(self) -> None:
        if self._tool_parser is None:
            return
        self._tool_parser.reset()
        # A reset clears the schemas along with the call in progress.
        if self._tool_schemas:
            self._tool_parser.set_streaming_tool_schemas(self._tool_schemas)
        self._tool_index_offset = self._next_tool_index

    def _attribute(self, chunks: list[GenAIChunk]) -> list[GenAIChunk]:
        """Put the pending token count on the first chunk of this flush."""
        if chunks:
            first = chunks[0]
            # The parser turns generated text into text, reasoning and
            # tool-call chunks; images reach a response by another route.
            assert isinstance(
                first, (GenAITextChunk, GenAIReasoningChunk, GenAIToolCall)
            )
            first.num_tokens = self._pending_num_tokens
            self._pending_num_tokens = 0
        return chunks

    def _emit(self, text: str, chunks: list[GenAIChunk]) -> None:
        """Deliver one span's text as the chunks that span produces."""
        if not text:
            return
        if self._span is _Span.REASONING:
            chunks.append(
                GenAIReasoningChunk(
                    text=text, prompt_tokens=self._prompt_tokens
                )
            )
        elif self._span is _Span.TOOL:
            self._emit_tool(text, chunks)
        else:
            self._emit_content(text, chunks)

    def _emit_text(self, text: str, chunks: list[GenAIChunk]) -> None:
        chunks.append(
            GenAITextChunk(text=text, prompt_tokens=self._prompt_tokens)
        )

    def _emit_tool(self, text: str, chunks: list[GenAIChunk]) -> None:
        """Stream one piece of a tool region through the model's tool parser."""
        assert self._tool_parser is not None
        tool_deltas = self._tool_parser.parse_delta(text)
        if tool_deltas is None:
            # Plain text: pass through.
            chunks.append(
                GenAITextChunk(text=text, prompt_tokens=self._prompt_tokens)
            )
            return
        # A non-None result means the parser owns this chunk: [] suppresses the
        # raw text (buffering inside/around a marker); otherwise each delta is
        # either pre-tool content or a tool-call fragment.
        for tool_delta in tool_deltas:
            if tool_delta.content is not None:
                chunks.append(
                    GenAITextChunk(
                        text=tool_delta.content,
                        prompt_tokens=self._prompt_tokens,
                    )
                )
            elif self._report_tool_calls:
                index = self._tool_index_offset + tool_delta.index
                self._next_tool_index = max(self._next_tool_index, index + 1)
                chunks.append(
                    GenAIToolCall(
                        index=index,
                        id=tool_delta.id,
                        name=tool_delta.name,
                        arguments=tool_delta.arguments,
                        prompt_tokens=self._prompt_tokens,
                    )
                )


class _StopStrings:
    """Cut a text stream before the first of a request's stop strings.

    Holds back a suffix that may still grow into a stop string.

    Matches the raw text, reasoning and tool-call markup included, as MAX
    Serve does. The FormatSpec parser matches content only, as the
    orchestrator does, so a stop string in reasoning ends a response here
    but not there.
    """

    def __init__(self, stops: Sequence[str]) -> None:
        # An empty string would match at once.
        literals = [regex.escape(stop) for stop in stops if stop]
        self._stops = regex.compile("|".join(literals) or "(?!)")
        self._held = ""
        self.matched = False

    def feed(self, text: str) -> str:
        """Returns the text that can be emitted; sets ``matched`` on a match."""
        buffer = self._held + text
        match = self._stops.search(buffer, partial=True)
        cut = len(buffer) if match is None else match.start()
        self.matched = match is not None and not match.partial
        self._held = "" if self.matched else buffer[cut:]
        return buffer[:cut]

    def finish(self) -> str:
        """Returns the held-back text, which never became a stop string."""
        held, self._held = self._held, ""
        return held


class ChatParserWorker(Worker):
    """Parse a model's text stream into structured chunks on the worker pool.

    Chained after detokenization, so the text stream flows worker-to-worker and
    the orchestrator never sits in the middle doing per-token parsing. The
    model's response format is fixed at construction; only the per-request tool
    information varies.
    """

    def __init__(self, config: ChatParserConfig) -> None:
        super().__init__(deploy_hints=["cpu"])
        self.config = config

    @worker_method()
    async def parse_stream(
        self,
        text_iter: AsyncIterable[RawTextChunk | GenAIStreamMetadata],
        tools: list[GenAITool],
        tool_choice: Literal["auto", "none"],
        # Required, not defaulted: the decorator's overloads resolve on arity,
        # so a default would let callers drop ``stop`` unseen.
        stop: list[str] | None,
        prompt_tokens: int,
        starts_in_reasoning: bool,
    ) -> AsyncIterator[GenAIChunk]:
        """Split a detokenizer's raw text deltas into structured chunks.

        *tools* and *tool_choice* are the request's own. *starts_in_reasoning*
        is the request's own decision, from the model's reasoning parser; the
        config's flag still applies when it is ``False``. A metadata packet
        passes through as it is.
        """
        config = (
            self.config.model_copy(update={"starts_in_reasoning": True})
            if starts_in_reasoning
            else self.config
        )
        parser = ChatChunkParser(
            config,
            {
                tool.name: tool.parameters
                for tool in tools
                if tool.parameters is not None
            },
            bool(tools),
            prompt_tokens,
            tool_choice != "none",
        )
        stops = _StopStrings(stop or [])
        deltas = aiter(text_iter)
        async for delta in deltas:
            if isinstance(delta, GenAIStreamMetadata):
                yield delta
                continue
            for chunk in parser.feed(stops.feed(delta.text), delta.num_tokens):
                yield chunk
            if stops.matched:
                # Closing the upstream stream cancels the model's request now
                # rather than when the request's scope ends.
                if isinstance(deltas, AsyncGenerator):
                    await deltas.aclose()
                break
        for chunk in [*parser.feed(stops.finish()), *parser.finish()]:
            yield chunk
