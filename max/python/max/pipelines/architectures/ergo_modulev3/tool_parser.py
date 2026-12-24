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
"""Tool-call parser and grammar for Ergo."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, ClassVar

from max._xgrammar.builtin_structural_tag import (
    register_model_structural_tag,
)
from max._xgrammar.openai_tool_call_schema import FunctionToolParam
from max._xgrammar.structural_tag import (
    AnyTokensFormat,
    ConstStringFormat,
    Format,
    JSONSchemaFormat,
    SequenceFormat,
    StructuralTag,
    TagFormat,
    TagsWithSeparatorFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
)
from max.pipelines.context.exceptions import InputError
from max.pipelines.lib.pipeline_variants.structured_output_backend import (
    build_xgrammar_tool_grammar,
)
from max.pipelines.lib.tool_parsing import (
    StructuralTagToolParser,
    generate_call_id,
    partial_tag_overlap,
    register,
)
from max.pipelines.modeling.types import ParsedToolCall, PipelineTokenizer

from .tokenizer import (
    CALL_BEGIN,
    CALL_END,
    REASONING_END,
    REASONING_START,
    special_token_ids,
)

_ARGS_KEY_RE = re.compile(r'[,{]\s*"arguments"\s*:\s*')

_NAME_VALUE_RE = re.compile(r'[,{]\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")')

_DECODER = json.JSONDecoder()

_STOP_TOKENS = ("<ctrl100>", "<eos>")

# The free text between calls excludes these when no tokenizer lists every
# special token.
_TEMPLATE_MARKERS = ("<ctrl0>", REASONING_START, REASONING_END, CALL_END)


def _args_text(body: str, is_complete: bool) -> str | None:
    """Returns the ``arguments`` value of a call frame as the model wrote it.

    Both parse paths read arguments here, so streaming and non-streaming
    return the same bytes. A value the model wrote as a JSON string is
    returned decoded, once the whole string has arrived.
    """
    match = _ARGS_KEY_RE.search(body)
    if match is None:
        return None
    start = match.end()
    try:
        value, end = _DECODER.raw_decode(body, start)
    except json.JSONDecodeError:
        if is_complete or body.startswith('"', start):
            return None
        return body[start:]
    if isinstance(value, str):
        return value
    return body[start:end]


def _name_before_args(body: str) -> str | None:
    """Returns the ``name`` written before the ``arguments`` key.

    Searching only ahead of the key keeps a ``name`` inside the arguments
    from passing for the tool's own.
    """
    args_match = _ARGS_KEY_RE.search(body)
    if args_match is None:
        return None
    match = _NAME_VALUE_RE.search(body[: args_match.start()])
    if match is None:
        return None
    try:
        name = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return name or None


def _name_of_frame(body: str) -> str | None:
    """Returns the ``name`` of a frame's JSON object, whatever its key order.

    Reads the first whole object and ignores what follows it, as
    :func:`_args_text` does, so a growing body that has given a name keeps
    giving it.
    """
    try:
        frame, _ = _DECODER.raw_decode(body.lstrip(" \t\n\r"))
    except json.JSONDecodeError:
        return None
    if not isinstance(frame, dict):
        return None
    name = frame.get("name")
    return name if isinstance(name, str) and name else None


def _call_bodies(text: str, start: int = 0) -> list[tuple[str, bool]]:
    """Returns ``(body, is_closed)`` for each call frame at or after ``start``.

    A frame ends at its ``<ctrl4>``, or unclosed at the next ``<ctrl3>``, so
    a frame the model abandons cannot swallow the next call.
    """
    bodies: list[tuple[str, bool]] = []
    begin = text.find(CALL_BEGIN, start)
    while begin != -1:
        body_start = begin + len(CALL_BEGIN)
        end = text.find(CALL_END, body_start)
        begin = text.find(CALL_BEGIN, body_start)
        if end != -1 and (begin == -1 or end < begin):
            bodies.append((text[body_start:end], True))
        elif begin != -1:
            bodies.append((text[body_start:begin], False))
        else:
            body = text[body_start:]
            overlap = max(
                partial_tag_overlap(body, CALL_END),
                partial_tag_overlap(body, CALL_BEGIN),
            )
            bodies.append((body[: len(body) - overlap], False))
    return bodies


def _call_tag(tool: FunctionToolParam, reject_unsupported: bool) -> TagFormat:
    """Returns the tag for one call, written compact.

    The frame is ``<ctrl3>{"name":NAME,"arguments":ARGUMENTS}<ctrl4>``, as the
    chat template writes it with ``tojson(separators=(',', ':'))``. A tool
    whose ``strict`` is false leaves its arguments untyped, as in the shared
    formats. A served request reaches here with ``strict`` already resolved
    by ``--tool-call-policy``, which by default resolves a missing ``strict``
    to false.
    """
    function = tool.function
    parameters: dict[str, Any] | bool = True
    if function.strict is not False and isinstance(function.parameters, dict):
        parameters = function.parameters
    name = json.dumps(function.name, ensure_ascii=False)
    return TagFormat(
        begin=TokenFormat(token=CALL_BEGIN),
        content=SequenceFormat(
            elements=[
                ConstStringFormat(value=f'{{"name":{name},"arguments":'),
                JSONSchemaFormat(
                    json_schema=parameters,
                    any_whitespace=False,
                    separators=(",", ":"),
                    strict_mode=False,
                    require_object_root=True,
                    reject_unsupported=reject_unsupported,
                ),
                ConstStringFormat(value="}"),
            ]
        ),
        end=TokenFormat(token=CALL_END),
    )


@register_model_structural_tag("ergo")
def _structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: object,
    tool_choice: str,
    reasoning: bool,
    reject_unsupported: bool = False,
    excluded_tokens: Sequence[int | str] = _TEMPLATE_MARKERS,
    **kwargs: object,
) -> StructuralTag:
    """Frames Ergo's calls, adapted from vLLM's Ergo output grammar.

    Under ``auto`` the text around the calls may hold any token but the
    other specials; ``required`` and a named choice allow only calls, and a
    named choice exactly one. The reasoning before the calls is not part of
    the grammar, unlike vLLM's, whose grammar holds the rest of the
    reasoning block through ``<ctrl2>``: the serving layer suspends the
    grammar until ``<ctrl2>`` or a ``<ctrl3>``, and the reasoning parser ends
    the reasoning at the same two tokens.
    """
    tags = [_call_tag(tool, reject_unsupported) for tool in tools]
    calls: Format
    if not tags:
        # An allowed-tools choice may leave no tool to call.
        calls = AnyTokensFormat(exclude_tokens=[*excluded_tokens, CALL_BEGIN])
    elif tool_choice == "auto":
        calls = TokenTriggeredTagsFormat(
            trigger_tokens=[CALL_BEGIN],
            tags=tags,
            exclude_tokens=list(excluded_tokens),
        )
    else:
        calls = TagsWithSeparatorFormat(
            tags=tags,
            separator="",
            at_least_one=True,
            stop_after_first=tool_choice == "forced",
        )
    return StructuralTag(format=calls)


def _excluded_tokens(
    tokenizer: PipelineTokenizer[Any, Any, Any] | None,
) -> Sequence[int | str]:
    """Returns every special token but the call opener and the stop tokens."""
    delegate = getattr(tokenizer, "delegate", None)
    if delegate is None:
        return _TEMPLATE_MARKERS
    allowed = set(delegate.convert_tokens_to_ids([CALL_BEGIN, *_STOP_TOKENS]))
    return sorted(special_token_ids(delegate) - allowed)


# TODO(alycm): keep the text after and between calls as content, as vLLM
# and the format spec do. The base class drops it.
# TODO(alycm): find the markers by token id, as vLLM's Rust parser and the
# format spec do. The base class finds them in the decoded text, so text
# that spells ``<ctrl3>`` with ordinary tokens is read as a call.
@register("ergo")
class ErgoToolParser(StructuralTagToolParser):
    """Parses Ergo tool calls.

    A call is ``<ctrl3>{"name":...,"arguments":{...}}<ctrl4>``, and a turn may
    hold several. Arguments are returned as the model wrote them. As in the
    other parsers on this base class, text after the first call is dropped.
    """

    CALL_BEGIN: ClassVar[str] = CALL_BEGIN
    CALL_END: ClassVar[str] = CALL_END

    XGRAMMAR_FORMAT: ClassVar[str] = "ergo"

    def _parse_complete_section(
        self, tool_section: str
    ) -> list[ParsedToolCall]:
        tool_calls: list[ParsedToolCall] = []
        for body, _ in _call_bodies(tool_section):
            name, args = self._split_tool_call_body(body, True)
            if name is None or args is None:
                continue
            tool_calls.append(
                ParsedToolCall(id=generate_call_id(), name=name, arguments=args)
            )
        return tool_calls

    def _split_tool_call_body(
        self, body: str, is_complete: bool
    ) -> tuple[str | None, str | None]:
        """Splits a frame into its name and its ``arguments`` text.

        Withholds both until the name has arrived. A name written after the
        arguments is known only once the frame's JSON object has closed,
        with or without the ``<ctrl4>`` after it.
        """
        name = _name_before_args(body) or _name_of_frame(body)
        if name is None:
            return (None, None)
        args = _args_text(body, is_complete)
        if args is None:
            return (None, None)
        return (name, args)

    def _extract_tool_id_and_name(
        self, header: str
    ) -> tuple[str | None, str | None]:
        # The header is the decoded name, which may hold spaces.
        if not header:
            return None, None
        return generate_call_id(), header

    def _extract_flat_call_bodies(
        self, marker_pos: int
    ) -> list[tuple[str, bool]]:
        """Bounds each frame at the next ``<ctrl3>`` as well as its ``<ctrl4>``.

        A frame that the next ``<ctrl3>`` cuts off is complete with no
        arguments, so the stream sends nothing more for it. What it sent
        before stays sent: the client gets it as a call whose arguments do
        not parse, while :meth:`parse_complete` drops it. The format spec
        closes such a frame as a partial call, and vLLM's Rust parser fails
        the turn.
        """
        bodies = _call_bodies(self._buffer, marker_pos)
        if not bodies:
            return []
        # Only the last frame can still grow.
        return [(body, True) for body, _ in bodies[:-1]] + [bodies[-1]]

    @staticmethod
    def generate_tool_call_grammar(
        response_format_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tokenizer: PipelineTokenizer[Any, Any, Any] | None = None,
        backend: str = "xgrammar",
        tool_choice: str | dict[str, Any] | None = None,
        reject_unsupported: bool = False,
        **kwargs: Any,
    ) -> str:
        """Builds the decode-time grammar that constrains tool calls.

        Args:
            response_format_schema: Optional JSON schema; when set, the
                grammar also accepts a JSON response matching it.
            tools: OpenAI-style tool dicts.
            tokenizer: The pipeline tokenizer, whose special tokens the text
                between calls excludes.
            backend: Structured-output backend; must be ``"xgrammar"``.
            tool_choice: ``"auto"``, ``"required"``, or a named choice.
            reject_unsupported: Whether to raise an error during grammar
                compilation when a tool's schema cannot be enforced.
            **kwargs: Ignored.

        Returns:
            The StructuralTag serialized as a JSON string.

        Raises:
            InputError: If ``backend`` is not ``"xgrammar"``.
        """
        if backend != "xgrammar":
            raise InputError(
                "Ergo constrained tool calling requires the xgrammar backend; "
                "run with --structured-output-backend=xgrammar."
            )
        return build_xgrammar_tool_grammar(
            ErgoToolParser.XGRAMMAR_FORMAT,
            tools or [],
            tool_choice if tool_choice is not None else "auto",
            response_format_schema=response_format_schema,
            reject_unsupported=reject_unsupported,
            excluded_tokens=_excluded_tokens(tokenizer),
        )
