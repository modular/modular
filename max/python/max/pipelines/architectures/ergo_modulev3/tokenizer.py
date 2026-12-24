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
"""Ergo tokenizer: the checkpoint's own tokenizer with Ergo's markers."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

import jinja2
import jinja2.ext
import jinja2.sandbox
import numpy as np
import numpy.typing as npt
from max.pipelines.context.exceptions import PromptTooLongError
from max.pipelines.lib.tokenizer import (
    ReasoningTextTokenizer,
    replace_unpaired_surrogates,
    resolve_single_special_token,
    run_with_default_executor,
)
from max.pipelines.modeling.types import (
    MessageContent,
    TextContentPart,
    TextGenerationRequestMessage,
    TextGenerationRequestTool,
    TokenIds,
)
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

if TYPE_CHECKING:
    from jinja2.parser import Parser
    from max.pipelines.lib.config import PipelineConfig

REASONING_START = "<ctrl1>"
REASONING_END = "<ctrl2>"
CALL_BEGIN = "<ctrl3>"
CALL_END = "<ctrl4>"

# Private-use code points around a control token the client wrote, the same
# two that transformers' ``mark_control_tokens`` uses.
_MARK_START = "\U000f0000"
_MARK_END = "\U000f0001"
_MARKS = re.compile(f"[{_MARK_START}{_MARK_END}]")

_T = TypeVar("_T")


def special_token_ids(delegate: PreTrainedTokenizerBase) -> set[int]:
    """Returns the ids of every added token flagged special.

    ``all_special_ids`` holds only the named special tokens, which for Ergo
    leaves out every ``<ctrlN>`` marker. The flag on the added token is what
    ``skip_special_tokens`` reads.
    """
    return {
        token_id
        for token_id, token in delegate.added_tokens_decoder.items()
        if token.special
    }


def _any_of(tokens: Iterable[str]) -> re.Pattern[str]:
    """Returns a regex that matches any of ``tokens``, the longest first."""
    longest_first = sorted(tokens, key=len, reverse=True)
    return re.compile("|".join(map(re.escape, longest_first)) or "(?!)")


class _GenerationBlock(jinja2.ext.Extension):
    """Parses the ``{% generation %}`` block that transformers adds to Jinja.

    transformers' ``AssistantTracker`` renders the block's body and records
    which tokens it wrote. Reading the template's literals needs only the
    body.
    """

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[jinja2.nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(
            ("name:endgeneration",), drop_needle=True
        )


def _template_literals(template: str) -> str:
    """Returns the template's raw text and string constants, joined by NULs.

    The NULs keep a token from matching across two literals.
    """
    # The options and tags transformers compiles chat templates with;
    # trimming changes the raw text.
    environment = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationBlock, "jinja2.ext.loopcontrols"],
    )
    ast = environment.parse(template)
    literals = {node.data for node in ast.find_all(jinja2.nodes.TemplateData)}
    literals |= {
        node.value
        for node in ast.find_all(jinja2.nodes.Const)
        if isinstance(node.value, str)
    }
    return "\0".join(literals)


def _mark(value: _T, control: re.Pattern[str]) -> _T:
    """Wraps each control token in the strings of ``value`` in the marks.

    Marks already in a string are dropped first, so a client cannot forge a
    marked token. Dict keys are not marked, as transformers'
    ``mark_control_tokens`` does not mark them.
    """
    marked: object = value
    if isinstance(value, str):
        marked = control.sub(
            f"{_MARK_START}\\g<0>{_MARK_END}", _MARKS.sub("", value)
        )
    elif isinstance(value, dict):
        marked = {key: _mark(item, control) for key, item in value.items()}
    elif isinstance(value, list):
        marked = [_mark(item, control) for item in value]
    elif isinstance(value, tuple):
        marked = tuple(_mark(item, control) for item in value)
    # Each branch rebuilds the value with its own type.
    return cast(_T, marked)


# TODO(alycm): move to max.pipelines.lib when a second checkpoint sets
# sanitize_control_tokens; nothing here is specific to Ergo.
class ControlTokenSanitizer:
    """Encodes the control tokens a client writes as plain text.

    The checkpoint sets ``sanitize_control_tokens``, which transformers
    honors when ``apply_chat_template`` tokenizes: a ``<ctrl3>`` in a message
    must not become the call marker. This follows transformers'
    ``mark_control_tokens`` and ``encode_marked_chat``: the control tokens in
    the client's strings are marked before rendering, and the rendered chat
    is encoded piece by piece, each marked token as text.

    Control tokens are the special tokens, and the other added tokens that
    the chat template's text contains, unless the tokenizer lists
    ``chat_control_tokens``.
    """

    def __init__(
        self, delegate: PreTrainedTokenizerFast, chat_template: str
    ) -> None:
        added = list(delegate.added_tokens_decoder.values())
        listed = getattr(delegate, "chat_control_tokens", None)
        if listed is None:
            listed = delegate.init_kwargs.get("chat_control_tokens")
        if listed is not None:
            named = set(listed)
            control = [
                t.content for t in added if t.special or t.content in named
            ]
        else:
            # Whitespace tokens are ordinary text in a template.
            literals = _template_literals(chat_template)
            control = [
                t.content
                for t in added
                if t.special
                or (t.content in literals and not t.content.isspace())
            ]
        self._control = _any_of(control)
        every = _any_of(delegate.added_tokens_encoder).pattern
        self._pieces = re.compile(
            f"{_MARK_START}({every}){_MARK_END}|[{_MARK_START}{_MARK_END}]"
        )
        self._delegate = delegate
        self._newline = self._encode("\n", as_text=False)

    def _encode(self, text: str, as_text: bool) -> list[int]:
        if not as_text:
            return self._delegate.encode(text, add_special_tokens=False)
        # The backend's pipeline without its added tokens, special or not.
        backend = self._delegate.backend_tokenizer
        if backend.normalizer is not None:
            text = backend.normalizer.normalize_str(text)
        splits = [text]
        if backend.pre_tokenizer is not None:
            splits = [
                split
                for split, _ in backend.pre_tokenizer.pre_tokenize_str(text)
            ]
        return [
            token.id
            for split in splits
            for token in backend.model.tokenize(split)
        ]

    def _encode_piece(self, piece: str, as_text: bool) -> list[int]:
        # As in transformers' encode_marked_chat: encoded after a newline
        # that is then removed, so a tokenizer that prefixes a space at the
        # start of a string adds none here. Ergo's tokenizer prefixes none;
        # the step is kept for parity, and costs a second encode only when
        # the newline merges with the piece.
        ids = self._encode("\n" + piece, as_text)
        if ids[: len(self._newline)] == self._newline:
            return ids[len(self._newline) :]
        return self._encode(piece, as_text)

    def encode(self, chat: str) -> list[int]:
        """Encodes a chat rendered from marked inputs.

        Raises:
            ValueError: If plain text still encodes to a marked token.
        """
        # Text and marked tokens alternate, with None for a lone mark. A lone
        # mark is dropped but still splits the text around it.
        pieces: list[str | None] = self._pieces.split(
            replace_unpaired_surrogates(chat)
        )
        ids = self._encode(pieces[0] or "", as_text=False)
        for index, piece in enumerate(pieces[1:], start=1):
            if not piece:
                continue
            as_text = index % 2 == 1
            piece_ids = self._encode_piece(piece, as_text)
            if (
                as_text
                and self._delegate.convert_tokens_to_ids(piece) in piece_ids
            ):
                raise ValueError(
                    f"Can't sanitize {piece!r}: the tokenizer produces it"
                    " from plain text"
                )
            ids += piece_ids
        return ids

    def mark_message(
        self, message: TextGenerationRequestMessage
    ) -> TextGenerationRequestMessage:
        """Returns ``message`` with the control tokens in its strings marked."""
        content = (
            _mark(message.content, self._control)
            if isinstance(message.content, str)
            else [
                part.model_copy(
                    update={"text": _mark(part.text, self._control)}
                )
                if isinstance(part, TextContentPart)
                else part
                for part in message.content
            ]
        )
        return message.model_copy(
            update={
                "content": content,
                "tool_calls": _mark(message.tool_calls, self._control),
                "tool_call_id": _mark(message.tool_call_id, self._control),
                "reasoning_content": _mark(
                    message.reasoning_content, self._control
                ),
            }
        )

    def mark(self, value: _T) -> _T:
        """Returns ``value`` with the control tokens in its strings marked."""
        return _mark(value, self._control)


def _join_text_parts(
    message: TextGenerationRequestMessage,
) -> TextGenerationRequestMessage:
    """Returns ``message`` with each run of adjacent text parts as one part.

    Ergo's template joins text parts with nothing, so a control token split
    across two parts forms again in the chat. transformers marks each part,
    so the token is not marked and encodes as the control token. Marking the
    joined text encodes it as text, as vLLM's Ergo renderer does.

    Used only when the checkpoint's own chat template renders the chat:
    not under an operator's ``--chat-template``, nor under a
    ``chat_template`` in the request's template options. Either can write
    text between parts, which the join would remove, so under them each
    part is marked alone, as in transformers, and a token split across
    parts still encodes as the token.
    """
    if isinstance(message.content, str):
        return message
    content: list[MessageContent] = []
    for part in message.content:
        last = content[-1] if content else None
        if isinstance(part, TextContentPart) and isinstance(
            last, TextContentPart
        ):
            content[-1] = last.model_copy(
                update={"text": last.text + part.text}
            )
        else:
            content.append(part)
    return message.model_copy(update={"content": content})


class ErgoTokenizer(ReasoningTextTokenizer):
    """Tokenizer for Ergo.

    Exposes the reasoning delimiters ``<ctrl1>`` and ``<ctrl2>`` for the
    reasoning parser. ``skipped_special_token_ids`` keeps only the call
    markers ``<ctrl3>`` and ``<ctrl4>`` in decoded text, because the tool
    parser reads calls from text. A request without ``tools`` runs no tool
    parser, so a call the model writes anyway reaches ``message.content``
    with its markers.

    When the checkpoint sets ``sanitize_control_tokens``, a chat prompt is
    encoded through :class:`ControlTokenSanitizer`.
    """

    reasoning_delimiters = (REASONING_START, REASONING_END)

    def __init__(
        self,
        model_path: str,
        pipeline_config: PipelineConfig,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path, pipeline_config, **kwargs)
        call_markers = {
            resolve_single_special_token(self.delegate, marker)
            for marker in (CALL_BEGIN, CALL_END)
        }
        self.skipped_special_token_ids: set[int] = (
            special_token_ids(self.delegate) - call_markers
        )
        sanitize = getattr(self.delegate, "sanitize_control_tokens", None)
        if sanitize is None:
            sanitize = self.delegate.init_kwargs.get(
                "sanitize_control_tokens", False
            )
        chat_template = self._chat_template or self.delegate.chat_template
        self._sanitizer: ControlTokenSanitizer | None = None
        if sanitize and isinstance(chat_template, str):
            assert isinstance(self.delegate, PreTrainedTokenizerFast)
            self._sanitizer = ControlTokenSanitizer(
                self.delegate, chat_template
            )
        elif sanitize:
            # The control tokens are read from one template's text. Serving
            # without the sanitizer would encode a client's control tokens.
            raise ValueError(
                f"{model_path} sets sanitize_control_tokens, but its chat"
                f" template is {type(chat_template).__name__}, not a string;"
                " pass one template with --chat-template"
            )

    async def decode(self, encoded: TokenIds, **kwargs: Any) -> str:
        """Decodes tokens, dropping every special id except the call markers.

        ``skip_special_tokens=True`` would drop the call markers too, so this
        filters by id and decodes with the flag off.
        """
        # A log-probability response decodes one id as a plain int.
        token_ids = np.atleast_1d(np.asarray(encoded))
        if not kwargs.get("skip_special_tokens", True):
            return await super().decode(token_ids, **kwargs)
        kept = [
            token_id
            for token_id in token_ids.tolist()
            if token_id not in self.skipped_special_token_ids
        ]
        return await super().decode(
            np.array(kept, dtype=np.int64),
            **{**kwargs, "skip_special_tokens": False},
        )

    async def _generate_prompt_and_token_ids(
        self,
        prompt: Sequence[int] | str | None,
        messages: list[TextGenerationRequestMessage],
        tools: list[TextGenerationRequestTool] | None = None,
        **chat_template_options: Any,
    ) -> tuple[str | list[int], npt.NDArray[np.integer[Any]]]:
        sanitizer = self._sanitizer
        if (
            sanitizer is None
            or isinstance(prompt, str | list)
            or not isinstance(messages, list)
        ):
            return await super()._generate_prompt_and_token_ids(
                prompt, messages, tools, **chat_template_options
            )
        marked, marked_ids = await run_with_default_executor(
            self._encode_marked_chat,
            sanitizer,
            messages,
            tools,
            chat_template_options,
        )
        ids = self._checked_text_ids(np.array(marked_ids, dtype=np.int64))
        if self.max_length and len(ids) > self.max_length:
            raise PromptTooLongError(len(ids), self.max_length)
        return _MARKS.sub("", marked), ids

    def _encode_marked_chat(
        self,
        sanitizer: ControlTokenSanitizer,
        messages: list[TextGenerationRequestMessage],
        tools: list[TextGenerationRequestTool] | None,
        chat_template_options: dict[str, Any],
    ) -> tuple[str, list[int]]:
        """Returns the chat rendered from marked inputs, and its ids.

        Marking walks every string in the conversation, as the render does,
        so both run off the event loop. Only the sanitizer reads the marks,
        so it encodes the chat in place of the chat encoder.
        """
        if (
            self._chat_template is None
            and chat_template_options.get("chat_template") is None
        ):
            messages = [_join_text_parts(message) for message in messages]
        # A request's chat_template is the template itself, not a string it
        # renders, so its control tokens stay tokens, as in transformers.
        options = {
            name: value if name == "chat_template" else sanitizer.mark(value)
            for name, value in chat_template_options.items()
        }
        chat = self.apply_chat_template(
            [sanitizer.mark_message(message) for message in messages],
            sanitizer.mark(tools),
            **options,
        )
        return chat, sanitizer.encode(chat)

    def _flatten_message(
        self, message: TextGenerationRequestMessage
    ) -> dict[str, Any]:
        """Returns the message with its text parts as a list.

        The chat template concatenates text parts with nothing between them,
        as transformers renders them. Flattening first would join them with
        a newline. ``flatten_content`` raises on a part that is not text, so
        every part that reaches the list is text.
        """
        flattened = message.flatten_content()
        if not isinstance(message.content, str):
            # flatten_content raises on a non-text part, so the filter drops
            # none. If it dropped one, the text on both sides would render
            # together without _join_text_parts joining it for marking.
            flattened["content"] = [
                {"type": "text", "text": part.text}
                for part in message.content
                if isinstance(part, TextContentPart)
            ]
        return flattened
