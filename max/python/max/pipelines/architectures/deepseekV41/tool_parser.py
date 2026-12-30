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
# ruff: noqa: RUF002

r"""DeepSeek-V4.1 tool-call parser for the checkpoint's DSML format.

V4.1 keeps V4's DSML layout but renames the tags, each now with a leading
space::

    \n\n<｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="location" string="true">Beijing</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

Parsing is delegated to the checkpoint's reference decoder
(``encoding_dsv41.py``) so the accepted grammar is exactly the official one.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType
from typing import Any, ClassVar

from max.pipelines.context.exceptions import InputError
from max.pipelines.lib.pipeline_variants.structured_output_backend import (
    build_xgrammar_tool_grammar,
)
from max.pipelines.lib.tool_parsing import (
    StructuralTagToolParser,
    generate_call_id,
    register,
)
from max.pipelines.modeling.types import ParsedToolCall, ParsedToolResponse

from . import encoding_dsv41
from .encoding_dsv41 import (
    dsml_token,
    tool_call_tag_name,
    tool_calls_block_name,
    tool_parameter_tag_name,
)

_HEADER_END = '">\n'
# Stands in for the real header when only the arguments are decoded.
_PLACEHOLDER_HEADER = f' name="_"{_HEADER_END}'


def _tool_name(name: str, call: Mapping[str, object]) -> str:
    # Decoders that split ``namespace::name`` get the name back as emitted,
    # so a namespaced call is never mistaken for a bare tool of that name.
    namespace = call.get("namespace")
    return name if namespace is None else f"{namespace}::{name}"


@register("deepseekv41")
class DeepseekV41ToolParser(StructuralTagToolParser):
    r"""Parses DeepSeek-V4.1 ``<｜DSML｜ calls>`` blocks into tool calls.

    The router hands this parser content only: the ``deepseekv4`` reasoning
    parser has already moved everything up to ``</think>`` into reasoning.
    A DSML block inside the reasoning is therefore never a tool call. The
    reference decoder rejects such output outright; here it stays verbatim in
    the reasoning.

    ``SECTION_BEGIN`` starts at the tag, because grammar enforcement matches
    it by token id and the ``\n\n`` the reference decoder requires before
    it merges into the preceding token. Content still ends before that blank
    line, as it parses. Arguments stream one complete parameter at a time;
    ``string="true|false"`` carries each value's type, so no schema is needed.
    """

    SECTION_BEGIN = f"<{dsml_token}{tool_calls_block_name}>\n"
    SECTION_END = f"</{dsml_token}{tool_calls_block_name}>"
    CALL_BEGIN = f"<{dsml_token}{tool_call_tag_name}"
    CALL_END = f"</{dsml_token}{tool_call_tag_name}>"
    PARAMETER_END: ClassVar[str] = f"</{dsml_token}{tool_parameter_tag_name}>\n"
    ENCODING: ClassVar[ModuleType] = encoding_dsv41
    # The reader takes nothing after the calls block.
    ENFORCE_TOOL_REGION_TO_EOS = True

    XGRAMMAR_FORMAT: ClassVar[str] = "deepseek_v41"

    @staticmethod
    def generate_tool_call_grammar(
        response_format_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        backend: str = "xgrammar",
        tool_choice: str | dict[str, Any] | None = None,
        reject_unsupported: bool = False,
        **kwargs: Any,
    ) -> str:
        """Generates a tool-call constrained-decoding grammar for DeepSeek-V4.1.

        Returns a serialized xgrammar ``StructuralTag`` that frames the
        ``<｜DSML｜ calls>`` / ``<｜DSML｜ invoke name="...">`` envelope and
        constrains each call's arguments to that tool's JSON schema, emitted
        as ``<｜DSML｜ parameter name=... string="true|false">`` values. When
        ``response_format_schema`` is provided, the grammar also accepts a
        schema-conforming JSON response as an alternative to a tool call.

        Args:
            response_format_schema: Optional JSON schema dict. When provided,
                the grammar also accepts a JSON response matching the schema.
            tools: OpenAI-style tool dicts.
            backend: Structured-output backend; must be ``"xgrammar"``.
            tool_choice: ``"auto"``, ``"required"``, or a named choice.
            reject_unsupported: Whether to raise an error during grammar
                compilation when a tool's schema cannot be enforced. Otherwise,
                the schema is enforced best-effort.
            **kwargs: Ignored; accepts ``tokenizer`` and other future kwargs.

        Returns:
            The StructuralTag serialized as a JSON string.
        """
        if backend != "xgrammar":
            raise InputError(
                "DeepSeek-V4.1 constrained tool calling requires the xgrammar "
                "backend; run with --structured-output-backend=xgrammar."
            )
        normalized_choice = tool_choice if tool_choice is not None else "auto"
        return build_xgrammar_tool_grammar(
            DeepseekV41ToolParser.XGRAMMAR_FORMAT,
            tools or [],
            normalized_choice,
            response_format_schema=response_format_schema,
            reject_unsupported=reject_unsupported,
        )

    @property
    def _start_marker(self) -> str:
        # Without the tag's trailing newline, so a response cut off right
        # after the tag still ends its content there.
        return "\n\n" + self.SECTION_BEGIN.rstrip("\n")

    def parse_complete(self, response: str) -> ParsedToolResponse:
        """Parses a complete response with the reference decoder.

        Output without any ``｜DSML｜`` token is returned as content, so plain
        replies never meet the decoder's special-token checks. Otherwise the
        reference decoder decides, in chat mode because reasoning was split
        off upstream; the response has its EOS stripped by detokenization, so
        it is restored first.

        Args:
            response: The content the model generated after its reasoning.

        Returns:
            The content before the tool-call block (``None`` when empty) and
            the parsed tool calls.

        Raises:
            ValueError: If the DSML is malformed or holds no tool call.
        """
        encoding = self.ENCODING
        if encoding.dsml_token not in response:
            return ParsedToolResponse(content=response, tool_calls=[])
        if response.endswith(self._start_marker):
            # Cut off before the section tag's newline, so no call was made.
            content = response[: -len(self._start_marker)].rstrip()
            return ParsedToolResponse(content=content or None, tool_calls=[])

        eos_token = encoding.eos_token
        text = (
            response if response.endswith(eos_token) else response + eos_token
        )
        try:
            message = encoding.parse_message_from_completion_text(
                text, thinking_mode="chat"
            )
        except AssertionError as e:
            # The reference decoder reports envelope errors with ``assert``.
            raise ValueError(f"Malformed DeepSeek-V4 tool calls: {e}") from e

        tool_calls = [
            ParsedToolCall(
                id=generate_call_id(),
                name=_tool_name(call["function"]["name"], call),
                arguments=call["function"]["arguments"],
            )
            for call in message["tool_calls"]
        ]
        if not tool_calls:
            # Raising lets the router drop the empty block from the content.
            raise ValueError("DeepSeek-V4 tool-call block holds no tool call")
        return ParsedToolResponse(
            content=message["content"] or None, tool_calls=tool_calls
        )

    def _parse_complete_section(
        self, tool_section: str
    ) -> list[ParsedToolCall]:
        """Decodes the invokes between the section markers.

        Raises:
            ValueError: If an invoke is malformed.
        """
        try:
            _, _, calls = self.ENCODING.parse_tool_calls(
                0, f">\n{tool_section}{self.SECTION_END}"
            )
        except AssertionError as e:
            raise ValueError(f"Malformed DeepSeek-V4 tool call: {e}") from e
        return [
            ParsedToolCall(
                id=generate_call_id(),
                name=_tool_name(call["name"], call),
                arguments=call["arguments"],
            )
            for call in calls
        ]

    def _decode_invoke(self, header: str, parameters: str) -> ParsedToolCall:
        """Decodes one invoke from its header and complete parameter lines."""
        (call,) = self._parse_complete_section(
            f"{self.CALL_BEGIN}{header}{parameters}{self.CALL_END}\n"
        )
        return call

    def _split_tool_call_body(
        self, body: str, is_complete: bool
    ) -> tuple[str | None, str | None]:
        r"""Splits `` name="..."`` plus ``">\n`` from the parameter lines."""
        end = body.find(_HEADER_END)
        if end == -1:
            return None, None
        end += len(_HEADER_END)
        return body[:end], body[end:]

    def _extract_tool_id_and_name(
        self, header: str
    ) -> tuple[str | None, str | None]:
        try:
            call = self._decode_invoke(header, "")
        except ValueError:
            return None, None
        return call.id, call.name

    def _format_args_for_streaming(
        self, args_text: str, is_complete: bool
    ) -> str:
        """Decodes the complete parameters seen so far into JSON.

        While the invoke is open the closing brace is withheld, so the
        streamed pieces concatenate to the complete parse's arguments. A
        malformed invoke stops streaming its arguments; the complete parse
        reports it.
        """
        if not is_complete:
            end = args_text.rfind(self.PARAMETER_END)
            if end == -1:
                return ""
            args_text = args_text[: end + len(self.PARAMETER_END)]
        try:
            arguments = self._decode_invoke(
                _PLACEHOLDER_HEADER, args_text
            ).arguments
        except ValueError:
            return ""
        return arguments if is_complete else arguments[:-1]
